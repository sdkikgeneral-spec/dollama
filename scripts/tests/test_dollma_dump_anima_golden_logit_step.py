# -*- coding: utf-8 -*-
"""dollma_dump_anima_golden.py の --logit-per-step (A2-P P6) のテスト。重み・GPU・diffusers 非依存。

実行: py -3.12 -m pytest scripts/tests/test_dollma_dump_anima_golden_logit_step.py -q
"""
import argparse
import inspect
import json
import os
import sys

import pytest
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
for _p in (_SCRIPTS, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dollma_dump_anima_golden as g
from test_dollma_dump_anima_golden_a0p import _FakeBlock


def _naive(q, k, scale=None):
    d = q.shape[-1]
    sc = 1.0 / d ** 0.5 if scale is None else scale
    return torch.matmul(q.float(), k.float().transpose(-1, -2)) * sc


def test_extrema_pos_matches_naive_incl_chunk_and_scale():
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(2, 5, 7, 4, generator=gen)
    k = torch.randn(2, 5, 9, 4, generator=gen)
    for sc in (None, 0.3):
        r = g.attn_logit_extrema_pos(q, k, scale=sc, head_chunk=2)     # 5 head を 2/2/1 に分割
        lg = _naive(q, k, sc)
        assert r["max"] == pytest.approx(float(lg.max()), rel=1e-6)
        assert r["min"] == pytest.approx(float(lg.min()), rel=1e-6)
        b, h, i, j = r["argmax"]
        assert float(lg[b, h, i, j]) == pytest.approx(r["max"], rel=1e-6)
        b, h, i, j = r["argmin"]
        assert float(lg[b, h, i, j]) == pytest.approx(r["min"], rel=1e-6)


def test_extrema_pos_head_index_is_global_not_chunk_local():
    q2, k2 = torch.zeros(1, 5, 3, 4), torch.zeros(1, 5, 3, 4)
    q2[0, 4, 1, :] = 10.0
    k2[0, 4, 2, :] = 10.0
    r = g.attn_logit_extrema_pos(q2, k2, head_chunk=2)
    assert r["argmax"] == (0, 4, 1, 2)


def test_extrema_pos_bool_mask_excludes_masked():
    q = torch.ones(1, 1, 2, 4)
    k = torch.ones(1, 1, 3, 4)
    k[0, 0, 1] = 100.0                                    # key1 を巨大にして mask で除外
    mask = torch.tensor([[True, False, True]]).reshape(1, 1, 1, 3).expand(1, 1, 2, 3)
    r = g.attn_logit_extrema_pos(q, k, attn_mask=mask)
    assert r["max"] < 10 and r["argmax"][3] != 1


def _run_probe(tags, install=True):
    torch.manual_seed(0)
    blk = _FakeBlock().eval()
    x = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(1))
    ctx = torch.randn(1, 3, 8, generator=torch.Generator().manual_seed(2))
    orig = F.scaled_dot_product_attention
    pr = g.StepLogitProbe(blk.attn1)
    if install:
        pr.install()
    outs = []
    with torch.no_grad():
        for t in tags:
            pr.tag = t
            outs.append(blk(x, ctx))
    pr.uninstall()
    assert F.scaled_dot_product_attention is orig        # 復元
    return outs, pr, blk, x


def test_step_probe_records_per_tag_only_for_target_module_and_keeps_bits():
    tags = [(0, "cond"), (0, "uncond"), None, (1, "cond")]
    outs, pr, blk, x = _run_probe(tags)
    ref, _, _, _ = _run_probe(tags, install=False)
    for a, b in zip(outs, ref):
        assert g.bitwise_equal(a, b)                       # 出力 bit 不変
    assert list(pr.records) == [(0, "cond"), (0, "uncond"), (1, "cond")]   # tag=None と attn2 は記録しない
    assert all(r["calls"] == 1 for r in pr.records.values())
    # 値は attn1 の q/k から素朴計算した logit と一致
    n, _ = blk.norm1(x)
    q = blk.attn1.norm_q(blk.attn1.to_q(n).unflatten(2, (2, -1)).transpose(1, 2))
    k = blk.attn1.norm_k(blk.attn1.to_k(n).unflatten(2, (2, -1)).transpose(1, 2))
    assert pr.records[(0, "cond")]["max"] == pytest.approx(float(_naive(q, k).max()), rel=1e-5)


def test_step_probe_merges_calls_under_same_tag():
    blk = _FakeBlock().eval()
    x = torch.randn(1, 5, 8)
    ctx = torch.randn(1, 3, 8)
    pr = g.StepLogitProbe(blk.attn1)
    pr.install()
    pr.tag = (0, "cond")
    with torch.no_grad():
        blk(x, ctx)
        blk(x * 3, ctx)
    pr.uninstall()
    assert pr.records[(0, "cond")]["calls"] == 2


def test_uninstall_cleanup_restores_and_is_idempotent():
    orig = F.scaled_dot_product_attention
    blk = _FakeBlock()
    pr = g.StepLogitProbe(blk.attn1)
    pr.install()
    assert F.scaled_dot_product_attention is not orig
    g.uninstall_sdpa_probe()                              # run_dump の finally 経路
    assert F.scaled_dot_product_attention is orig
    assert not blk.attn1._forward_hooks and not blk.attn1._forward_pre_hooks
    g.uninstall_sdpa_probe()
    assert F.scaled_dot_product_attention is orig


GOOD = {"seed": 1234, "prompt_id": "p2", "size": 1024, "dtype": "fp32", "device": "cuda",
        "sigma_schedule": "simple", "steps": 30}


def _rec(mx, arg, mn=-1.0):
    return {"max": mx, "min": mn, "argmax": arg, "argmin": (0, 0, 0, 0), "calls": 1}


def test_report_match_with_offline_and_overall_max_elsewhere():
    recs = {(0, "cond"): _rec(216.1411, (0, 13, 1851, 64), -14.3237),
            (0, "uncond"): _rec(100.0, (0, 1, 1, 1)),
            (3, "uncond"): _rec(216.7466, (0, 2, 2, 2), -19.5520)}
    rep = g.logit_per_step_report(recs, 25, 30, conditions=GOOD)
    chk = rep["check_step0_cond_vs_offline"]
    assert chk["state"] == "match" and chk["position_match"] is True
    assert rep["overall_max"]["step"] == 3 and rep["overall_max"]["kind"] == "uncond"
    assert rep["overall_max"]["vs_golden_running_max"] == pytest.approx(0.0, abs=1e-9)
    assert [(r["step"], r["kind"]) for r in rep["rows"]] == [(0, "cond"), (0, "uncond"), (3, "uncond")]
    json.dumps(rep)                                       # JSON 化できる


def test_report_mismatch_and_tolerance_edge():
    ref = g.OFFLINE_B25_ATTN1_STEP0_COND["max"]
    pos = (0, 13, 1851, 64)
    bad = g.logit_per_step_report({(0, "cond"): _rec(216.7466, pos)}, 25, 1, conditions=GOOD)
    assert bad["check_step0_cond_vs_offline"]["state"] == "mismatch"
    ok = g.logit_per_step_report({(0, "cond"): _rec(ref * (1 + 0.5e-4), pos)}, 25, 1, conditions=GOOD)
    assert ok["check_step0_cond_vs_offline"]["state"] == "match"
    off = g.logit_per_step_report({(0, "cond"): _rec(ref * (1 + 2e-4), pos)}, 25, 1, conditions=GOOD)
    assert off["check_step0_cond_vs_offline"]["state"] == "mismatch"


def test_report_na_when_not_block25_or_no_step0_cond():
    z = (0, 0, 0, 0)
    assert g.logit_per_step_report({(0, "cond"): _rec(1.0, z)}, 7, 1, conditions=GOOD)["check_step0_cond_vs_offline"]["state"] == "n/a"
    assert g.logit_per_step_report({(1, "cond"): _rec(1.0, z)}, 25, 2, conditions=GOOD)["check_step0_cond_vs_offline"]["state"] == "n/a"
    assert "overall_max" not in g.logit_per_step_report({}, 25, 0)


@pytest.mark.parametrize("key,val", [("dtype", "bf16"), ("seed", 1), ("prompt_id", "p1"), ("size", 512),
                                     ("sigma_schedule", "beta"), ("device", "cpu")])
def test_report_na_when_run_conditions_differ_from_golden(key, val):
    pos = (0, 13, 1851, 64)
    rep = g.logit_per_step_report({(0, "cond"): _rec(150.0, pos)}, 25, 1, conditions={**GOOD, key: val})
    chk = rep["check_step0_cond_vs_offline"]
    assert chk["state"] == "n/a" and key in chk["msg"]            # 条件違いを「オフライン計算の誤り」にしない
    assert rep["conditions"][key] == val                          # 実行条件が記録される


def test_report_na_without_conditions_and_records_conditions():
    rep = g.logit_per_step_report({(0, "cond"): _rec(216.1411, (0, 13, 1851, 64))}, 25, 1)
    assert rep["check_step0_cond_vs_offline"]["state"] == "n/a"
    assert g.logit_per_step_report({}, 25, 0, conditions=GOOD)["conditions"] == GOOD


def test_load_offline_reference_reads_repo_ruler_json_and_matches_constants():
    ref, src = g.load_offline_reference()
    if "ruler.json" not in src or src.startswith("constant"):
        pytest.skip("repo に ruler.json が無い環境")
    assert ref["max"] == pytest.approx(g.OFFLINE_B25_ATTN1_STEP0_COND["max"], abs=1e-3)
    assert tuple(ref["argmax"]) == g.OFFLINE_B25_ATTN1_STEP0_COND["argmax"]


def test_load_offline_reference_fallback_and_conflict_stops(tmp_path):
    ref, src = g.load_offline_reference(str(tmp_path / "none.json"))
    assert ref == g.OFFLINE_B25_ATTN1_STEP0_COND and src.startswith("constant")
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"logit_b25_attn1": {"max": 200.0, "min": -14.3237, "argmax": [13, 1851, 64]}}))
    with pytest.raises(RuntimeError):
        g.load_offline_reference(str(p))
    p.write_text(json.dumps({"logit_b25_attn1": {"max": 216.14107877455405, "min": -14.32365779585547,
                                                 "argmax": [13, 1851, 64]}}))
    ref, src = g.load_offline_reference(str(p))
    assert src.startswith("ruler.json") and ref["max"] == pytest.approx(216.1411, abs=1e-3)


def test_validate_args_rules():
    base = dict(determinism=False, capture_blocks="0", tf_bf16=False, dtype="fp32")

    def ns(**kw):
        return argparse.Namespace(**{**base, **kw})
    assert g.validate_args(ns(logit_per_step=True, extra_hooks=False, logit_block=25)) is None
    assert "併用不可" in g.validate_args(ns(logit_per_step=True, extra_hooks=True, logit_block=25))
    assert "範囲外" in g.validate_args(ns(logit_per_step=True, extra_hooks=False, logit_block=99))
    assert g.validate_args(ns(logit_per_step=False, extra_hooks=True, logit_block=99)) is None   # OFF なら無関係


def test_out_dir_guard_refuses_existing_golden(tmp_path):
    assert g.check_logit_out_dir(str(tmp_path)) is None
    (tmp_path / "anima_io.safetensors").write_bytes(b"x")
    assert "上書きしない" in g.check_logit_out_dir(str(tmp_path))
    d2 = tmp_path / "d2"
    d2.mkdir()
    (d2 / "anima_golden_meta.json").write_text("{}")
    assert g.check_logit_out_dir(str(d2)) is not None


def test_main_cli_rejects_existing_golden_dir(monkeypatch, tmp_path):
    (tmp_path / "anima_io.safetensors").write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["x", "--out-dir", str(tmp_path), "--logit-per-step"])
    monkeypatch.setattr(g, "run_dump", lambda *a, **k: pytest.fail("run_dump が呼ばれた"))
    with pytest.raises(SystemExit) as e:
        g.main()
    assert e.value.code == 2
    assert (tmp_path / "anima_io.safetensors").read_bytes() == b"x"      # 既存を触っていない


def test_default_off_cli_and_source_gating():
    # フラグ OFF が既定。run_dump の probe 生成・tag 設定・JSON 出力は全て step_probe / フラグ判定の内側にある
    main_src = inspect.getsource(g.main)
    assert 'dest="logit_per_step", action="store_true"' in main_src
    src = inspect.getsource(g._run_dump_impl)
    gate = src.index('getattr(args, "logit_per_step", False)')
    assert src.index("StepLogitProbe(") > gate
    assert src.count("step_probe is not None") >= 4
    # OFF のとき golden の tensors / meta に logit-per-step 由来のものを書かない
    assert "tensors[" not in inspect.getsource(g.logit_per_step_report)
    assert "meta[" not in src[src.index("step_probe = None"):src.index("loop_sec = time.time()")]
    # meta の新キーも OFF では足さない
    i = src.index('meta["logit_per_step"]')
    assert src[:i].rstrip().splitlines()[-1].strip() == "if step_probe is not None:       # OFF では meta にも新キーを足さない (既定出力不変)"


def test_flag_off_leaves_sdpa_unpatched():
    # probe を作らない既定経路では F.scaled_dot_product_attention は素のまま = 既定出力 bit 不変の前提
    assert F.scaled_dot_product_attention.__module__ != g.__name__
    assert g.StepLogitProbe._active is None
