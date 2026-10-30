# -*- coding: utf-8 -*-
"""dollma_dump_anima_golden.py の --capture-phase / --check-uncond / --exclude-regex (A2-2 U0) のテスト。

重み・GPU・diffusers 非依存。実行: py -3.12 -m pytest scripts/tests/test_dollma_dump_anima_golden_uncond.py -q
"""
import inspect
import os
import re
import sys

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import dollma_dump_anima_golden as g


def _golden(seed=0, uncond=False):
    """最小の io 風 dict (保存キー = <name>_f32)。uncond=True は block/出力段だけ値が違う。"""
    gen = torch.Generator().manual_seed(seed)

    def r(*shape, off=0):
        return torch.randn(*shape, generator=torch.Generator().manual_seed(off))
    d = {}
    for k, off in (("dit_out_step0_uncond", 1), ("denoised_step0", 2), ("denoised_last", 3), ("traj_x_000", 4),
                   ("traj_x_001", 5), ("dit_temb", 6), ("dit_embedded_timestep", 7), ("dit_rope_cos", 8),
                   ("dit_rope_sin", 9), ("dit_time_proj", 10), ("dit_patch_embed_in", 11),
                   ("neg_adapter_out_512", 12), ("dit_b0_in_hidden", 13)):
        d[k + "_f32"] = r(3, off=off)
    for bi in (0, 15, 25, 27):
        d[f"dit_b{bi}_in_ctx_f32"] = d["neg_adapter_out_512_f32"].clone() if uncond else r(3, off=99 + bi)
    d["dit_b0_attn1_out_f32"] = r(3, off=21 if uncond else 22)           # block 内部は cond/uncond で違う
    d["dit_norm_out_out_f32"] = r(3, off=31 if uncond else 32)
    d["dit_proj_out_out_f32"] = r(3, off=41 if uncond else 42)
    return d


def test_check_uncond_all_pass():
    res = g.check_uncond_gates(_golden(uncond=False), _golden(uncond=True))
    assert res and all(ok for _, _, ok, _ in res), [r for r in res if not r[2]]
    assert {r[0] for r in res} == {"a", "b", "c", "d"}


@pytest.mark.parametrize("key,gate", [("dit_out_step0_uncond_f32", "a"), ("traj_x_001_f32", "a"),
                                      ("denoised_last_f32", "a"), ("dit_b0_in_hidden_f32", "b"),
                                      ("dit_b0_in_ctx_f32", "c"), ("dit_b25_in_ctx_f32", "c"),
                                      ("neg_adapter_out_512_f32", "c"), ("dit_temb_f32", "d"),
                                      ("dit_rope_sin_f32", "d")])
def test_check_uncond_detects_each_gate(key, gate):
    unc = _golden(uncond=True)
    unc[key] = unc[key] + 1e-7 if key != "dit_b0_in_ctx_f32" else unc[key] * 2
    res = g.check_uncond_gates(_golden(uncond=False), unc)
    assert any(r[0] == gate and not r[2] for r in res)


def test_check_uncond_missing_key_and_traj_mismatch_fail():
    unc = _golden(uncond=True)
    del unc["dit_temb_f32"]
    assert any(r[1] == "dit_temb" and not r[2] for r in g.check_uncond_gates(_golden(), unc))
    unc = _golden(uncond=True)
    del unc["traj_x_001_f32"]
    res = g.check_uncond_gates(_golden(), unc)
    assert any(r[1] == "traj_x_*" and not r[2] for r in res)
    assert not all(r[2] for r in g.check_uncond_gates({}, {}))            # 空一致を許さない


def test_filter_excluded_and_uncond_excludes():
    d = _golden()
    kept, n = g.filter_excluded(d, g.UNCOND_COMPARE_EXCLUDES)
    assert n == 8   # b0 in_hidden/attn1_out + b0/15/25/27 in_ctx (計 6) + norm_out_out + proj_out_out
    assert not any(re.match(r"^dit_b\d+_", k) for k in kept)
    assert "dit_norm_out_out_f32" not in kept and "dit_proj_out_out_f32" not in kept
    assert "dit_temb_f32" in kept and "dit_rope_cos_f32" in kept and "dit_patch_embed_in_f32" in kept


def test_cmd_compare_common_with_exclude(tmp_path):
    from safetensors.torch import save_file
    a, b = _golden(uncond=False), _golden(uncond=True)
    pa, pb = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    save_file({k: v.contiguous() for k, v in a.items()}, str(pa))
    save_file({k: v.contiguous() for k, v in b.items()}, str(pb))
    assert not g.cmd_compare(str(pa), str(pb), common=True)                       # 除外なしは block キー差で FAIL
    # 除外後の共通キー (temb / rope / traj / neg_adapter 等) は 2 つの golden で同値 → bit 一致
    assert g.cmd_compare(str(pa), str(pb), common=True, exclude=g.UNCOND_COMPARE_EXCLUDES)
    with pytest.raises(SystemExit):
        g.cmd_compare(str(pa), str(pb), common=False, exclude=["x"])               # --common 必須


def test_cli_defaults_and_choices():
    src = inspect.getsource(g.main)
    assert 'choices=CAPTURE_PHASES, default="cond"' in src
    assert g.CAPTURE_PHASES == ("cond", "uncond")
    assert "--check-uncond" in src and "--exclude-regex" in src


def test_default_cond_capture_flags_unchanged_in_source():
    # 既定 cond では pc の capture 引数 = is_first (従来) ・pu は従来の False (= is_first and phase=="uncond" が偽)
    src = inspect.getsource(g._run_dump_impl)
    assert 'is_first and capture_phase == "cond"' in src and 'is_first and capture_phase == "uncond"' in src
    i_pc = src.index("pc = dit(")
    i_h1 = src.index('if is_first and capture_phase == "cond":', i_pc)
    i_pu = src.index("pu = dit(")
    assert i_pc < i_h1 < i_pu                       # cond の取り込みは従来どおり pu の前
    i_h2 = src.index('if is_first and capture_phase == "uncond":', i_pu)
    assert i_h2 > i_pu                              # uncond の取り込みは pu の後
    # meta は既定 cond では新キーを足さない
    j = src.index('meta["capture_phase"]')
    assert src[:j].rstrip().splitlines()[-1].strip().startswith('if capture_phase != "cond"')
    assert 'capture_phase = getattr(args, "capture_phase", "cond")' in src


def test_harvest_semantics_via_recorder_fake():
    # 捕捉 forward でだけ rec.tensors が溜まり、capture=False の forward では溜まらない (uncond 捕捉の前提)
    from test_dollma_dump_anima_golden_a0p import _FakeBlock
    torch.manual_seed(0)
    blk = _FakeBlock().eval()
    rec = g.Recorder()
    g.register_block_capture(rec, blk, 0, True)
    x, ctx = torch.randn(1, 5, 8), torch.randn(1, 3, 8)
    with torch.no_grad():
        rec.capture = False
        blk(x, ctx)                                  # cond forward 側 (捕捉しない)
        assert not rec.tensors
        rec.capture = True
        blk(x, ctx * 2)                              # uncond forward 側 (捕捉する)
    rec.remove()
    assert torch.equal(rec.tensors["dit_b0_in_ctx"], ctx * 2) and "dit_b0_in_hidden" in rec.tensors


def test_evaluate_gates_ctx_name():
    gt = g.evaluate_gates(None, None, True, None, vae_checked=False)
    assert "b0_ctx_equals_pos_adapter_out" in gt
    gt = g.evaluate_gates(None, None, True, None, vae_checked=False, ctx_gate_name="b0_ctx_equals_neg_adapter_out")
    assert "b0_ctx_equals_neg_adapter_out" in gt and "b0_ctx_equals_pos_adapter_out" not in gt


def test_main_rejects_existing_golden_dir_for_uncond(monkeypatch, tmp_path):
    (tmp_path / "anima_io.safetensors").write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["x", "--out-dir", str(tmp_path), "--capture-phase", "uncond"])
    monkeypatch.setattr(g, "run_dump", lambda *a, **k: pytest.fail("run_dump が呼ばれた"))
    with pytest.raises(SystemExit) as e:
        g.main()
    assert e.value.code == 2
    assert (tmp_path / "anima_io.safetensors").read_bytes() == b"x"


# ---- 既定 cond が U0 前 (4e24cc7) と同じ振る舞いか: 旧版を一時モジュールとして読み込み関数単位で突合 ----
def _load_old_module(tmp_path):
    import importlib.util
    import subprocess
    try:
        src = subprocess.run(["git", "show", "4e24cc7:scripts/dollma_dump_anima_golden.py"], capture_output=True,
                             cwd=_SCRIPTS, check=True).stdout
    except Exception as e:                                       # git 無し / shallow clone 等
        pytest.skip(f"旧版を取得できない: {e}")
    p = tmp_path / "dollma_dump_anima_golden_old.py"
    p.write_bytes(src)
    spec = importlib.util.spec_from_file_location("dollma_dump_anima_golden_old", str(p))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_default_cond_matches_pre_u0_module(tmp_path):
    from test_dollma_dump_anima_golden_a0p import _FakeBlock
    old = _load_old_module(tmp_path)

    def capture(mod):
        torch.manual_seed(0)
        blk = _FakeBlock().eval()
        rec = mod.Recorder()
        mod.register_block_capture(rec, blk, 0, True)
        rec.capture = True
        rec.running_on = True
        with torch.no_grad():
            out = blk(torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(1)),
                      torch.randn(1, 3, 8, generator=torch.Generator().manual_seed(2)))
        rec.remove()
        return out, dict(rec.tensors)
    o_new, t_new = capture(g)
    o_old, t_old = capture(old)
    assert torch.equal(o_new, o_old) and list(t_new) == list(t_old)
    assert all(torch.equal(t_new[k], t_old[k]) for k in t_new)
    # ゲート評価 (既定引数)・保存規則・共通キー比較は旧版と同じ
    args = (1e-8, {"max_abs_diff": 1e-6, "time_conv_total_calls_in_t1_decode": 0}, True, 1e-7)
    assert g.evaluate_gates(*args) == old.evaluate_gates(*args)
    d = _golden(uncond=False)
    ns, nm = g.build_save_dict(d)[:2], old.build_save_dict(d)[:2]
    assert list(ns[0]) == list(nm[0]) and ns[1] == nm[1]
    assert g.compare_common(d, d) == old.compare_common(d, d)


def test_default_cond_denoise_loop_not_runnable_here_but_flags_off_by_default():
    # _run_dump_impl 本体 (denoise ループ) は diffusers_anima と実重みが要るため開発機では実行できない。
    # 既定 cond の capture 引数が従来式 (is_first / False) に帰着することは、ソース構造テスト
    # (test_default_cond_capture_flags_unchanged_in_source) と研究機での既定 run の --compare で担保する。
    assert g.CAPTURE_PHASES[0] == "cond"
