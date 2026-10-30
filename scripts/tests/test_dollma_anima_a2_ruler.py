# -*- coding: utf-8 -*-
"""dollma_anima_a2_ruler.py のテスト (合成 safetensors で全経路・重み/golden 実物は不要)。

実行: py -3.12 -m pytest scripts/tests/test_dollma_anima_a2_ruler.py -q
"""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import dollma_anima_a2_ruler as R
from safetensors.numpy import save_file

S, C = 16, 32


def _make_block(rng, massive=True):
    hin = rng.standard_normal((1, S, C)).astype(np.float32)
    if massive:
        hin[0, 3, 5] = 5000.0
    ys = {n: rng.standard_normal((1, S, C)).astype(np.float32) for n in R.BRANCHES}
    gs = {n: rng.standard_normal((1, 1, C)).astype(np.float32) for n in R.BRANCHES}   # [B,1,C]
    out = hin.astype(np.float64)
    for n in R.BRANCHES:
        out = out + gs[n].astype(np.float64) * ys[n].astype(np.float64)
    return hin, ys, gs, out.astype(np.float32)


def _put(d, p, hin, ys, gs, out):
    d[f"{p}_in_hidden_f32"] = hin
    d[f"{p}_out_f32"] = out
    for n in R.BRANCHES:
        d[f"{p}_{n}_out_f32"] = ys[n]
        d[f"{p}_{R.GATE_NAME[n]}_gate_f32"] = gs[n]


def _rope_tables(d, s):
    pos = np.arange(s)[:, None]
    freq = 1.0 / (100.0 ** (np.arange(d // 2) / (d // 2)))
    ang = pos * freq[None]
    ang = np.concatenate([ang, ang], axis=-1)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


@pytest.fixture()
def golden(tmp_path):
    rng = np.random.default_rng(1)
    d = {}
    for b in (0, 7):
        hin, ys, gs, out = _make_block(rng)
        _put(d, f"dit_b{b}", hin, ys, gs, out)
        # tfbf16: 入力・y・gate・out を bf16 丸め (残差丸めを模す)
        r = R.bf16_round
        _put(d, f"dit_b{b}_tfbf16", r(hin), {n: r(ys[n]) for n in ys}, {n: r(gs[n]) for n in gs}, r(out))
    # logit 用: H=2, D=8
    H, D = 2, 8
    q = rng.standard_normal((1, H, S, D)).astype(np.float32)
    k = rng.standard_normal((1, H, S, D)).astype(np.float32)
    cos, sin = _rope_tables(D, S)
    d["dit_b25_attn1_q_normed_f32"] = q
    d["dit_b25_attn1_k_normed_f32"] = k
    d["dit_rope_cos_f32"] = cos
    d["dit_rope_sin_f32"] = sin
    p = tmp_path / "g.safetensors"
    save_file(d, str(p))
    return str(p), (q, k, cos, sin)


def test_selftest():
    assert R.selftest()


def test_bf16_round_is_bf16_representable():
    x = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    r = R.bf16_round(x)
    assert np.all((r.view(np.uint32) & 0xFFFF) == 0)
    assert np.max(np.abs(r - x) / np.abs(x)) <= 2.0 ** -8 + 1e-9


def test_detect_blocks(golden):
    g = R.Golden(golden[0])
    assert R.detect_blocks(g.keys()) == [0, 7]


def test_massive_mask_threshold():
    x = np.ones((10, 4))
    x[4, 0] = 32.0       # 行 max = 32 = 32 * median(1) → 厳密に > ではないので massive でない
    x[6, 0] = 32.5
    m, _, med = R.massive_mask(x)
    assert med == 1.0 and m.tolist() == [i == 6 for i in range(10)]


def test_manifest_hash_is_content(golden):
    g = R.Golden(golden[0])
    a = g.get("dit_b0_out_f32")
    assert g.manifest["dit_b0_out_f32"]["sha256"] == hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    assert g.manifest["dit_b0_out_f32"]["shape"] == [1, S, C]


def test_run_full_path(golden, tmp_path):
    path, _ = golden
    out_dir = str(tmp_path / "o")
    rep = R.run(path, out_dir)
    assert rep["verdict"]["identity"] in ("PASS", "PASS(ulp)")      # massive token 入りは fp32 丸めで rel_l2 が 1e-6 を超え得る
    for r in rep["blocks"]:
        assert r["fp32_identity"]["ulp_err"] < R.IDENT_ULP_OK
        assert r["massive"]["n_massive"] == 1 and r["massive"]["massive_token_idx"] == [3]
        tf = r["tfbf16"]
        assert set(tf["branches"]["all"]) == set(R.BRANCHES)
        assert tf["branches"]["massive"]["attn1"]["y"]["n_tokens"] == 1
        assert tf["branches"]["non_massive"]["ff"]["gy_fp32_gate"]["n_tokens"] == S - 1
        assert 0 < tf["out"]["all"]["rel_l2"] < 1e-2
        assert tf["delta"]["all"]["cos"] > 0.99
    for f in ("ruler.json", "ruler.txt", "ruler_manifest.json"):
        assert os.path.isfile(os.path.join(out_dir, f))
    with open(os.path.join(out_dir, "ruler_manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    assert "dit_b0_tfbf16_ff_out_f32" in man and "dit_rope_cos_f32" in man


def test_identity_stop_when_gate_misread(tmp_path):
    """gate を取り違えた状況 (norm1 の gate を ff に使った) だと恒等式が STOP になる。"""
    rng = np.random.default_rng(2)
    hin, ys, gs, out = _make_block(rng, massive=False)
    gs_bad = dict(gs)
    gs_bad["ff"] = gs["attn1"]
    d = {}
    _put(d, "dit_b0", hin, ys, gs_bad, out)
    p = str(tmp_path / "bad.safetensors")
    save_file(d, p)
    rep = R.run(p, str(tmp_path / "o"))
    assert rep["verdict"]["identity"] == "STOP"
    assert rep["blocks"][0]["tfbf16"] is None          # tfbf16 キー無しでも落ちない
    assert rep["logit_b25_attn1"] is None


@pytest.mark.parametrize("gshape", [(C,), (1, C), (1, 1, C), (1, S, C)])
def test_gate_shapes(gshape):
    out = R.as_gate(np.ones(gshape, dtype=np.float32), S, C)
    assert out.shape[1] == C and out.shape[0] in (1, S)
    with pytest.raises(ValueError):
        R.as_gate(np.ones((2, 1, C)), S, C)


def test_logit_matches_complex_rotation(golden):
    _, (q, k, cos, sin) = golden
    res = R.attn_logit_extrema_offline(q, k, cos, sin)
    D = q.shape[-1]
    h = D // 2

    def rot(x):
        # 前半=実部・後半=虚部の複素回転 (rotate_half 型 RoPE と等価・cos/sin は前半=後半の共通角)
        z = (x[..., :h] + 1j * x[..., h:]).astype(np.complex128)
        ang = np.arctan2(sin[:, :h], cos[:, :h]).astype(np.float64)
        z = z * np.exp(1j * ang)[None]
        return np.concatenate([z.real, z.imag], axis=-1)
    qq, kk = rot(q[0].astype(np.float64)), rot(k[0].astype(np.float64))
    lg = np.einsum("hsd,htd->hst", qq, kk) / np.sqrt(D)
    assert abs(res["max"] - lg.max()) < 1e-4 and abs(res["min"] - lg.min()) < 1e-4
    hh, qi, ki = res["argmax"]
    assert abs(lg[hh, qi, ki] - lg.max()) < 1e-4


def test_logit_layout_variants_agree(golden):
    _, (q, k, cos, sin) = golden
    a = R.attn_logit_extrema_offline(q, k, cos, sin)
    b = R.attn_logit_extrema_offline(q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), cos, sin)
    flat = lambda x: x.transpose(0, 2, 1, 3).reshape(1, S, -1)
    c = R.attn_logit_extrema_offline(flat(q), flat(k), cos, sin)
    assert a["max"] == pytest.approx(b["max"]) and a["max"] == pytest.approx(c["max"])


def test_logit_meta_verdict(golden, tmp_path):
    path, _ = golden
    rep0 = R.run(path, str(tmp_path / "a"))
    mx, mn = rep0["logit_b25_attn1"]["max"], rep0["logit_b25_attn1"]["min"]
    meta = tmp_path / "m.json"
    meta.write_text(json.dumps({"attn_logit": {"dit/block25_attn1_logit": {"max": mx, "min": mn}}}), encoding="utf-8")
    assert R.run(path, str(tmp_path / "b"), str(meta))["verdict"]["p6"] == "不要"
    meta.write_text(json.dumps({"attn_logit": {"dit/block25_attn1_logit": {"max": mx * 3, "min": mn}}}), encoding="utf-8")
    assert R.run(path, str(tmp_path / "c"), str(meta))["verdict"]["p6"] == "要"


def test_uniform_offset_is_not_ulp_pass(tmp_path):
    """massive 入り block の out に一律 1e-3 を足した (小さい要素で明確な誤り) golden は PASS/PASS(ulp) にならない。"""
    rng = np.random.default_rng(3)
    hin, ys, gs, out = _make_block(rng, massive=True)
    d = {}
    _put(d, "dit_b0", hin, ys, gs, (out + np.float32(1e-3)).astype(np.float32))
    p = str(tmp_path / "off.safetensors")
    save_file(d, p)
    rep = R.run(p, str(tmp_path / "o"))
    b = rep["blocks"][0]
    assert b["fp32_identity"]["ulp_err"] > R.IDENT_ULP_OK
    assert b["fp32_identity_verdict"] not in ("PASS", "PASS(ulp)")
    assert rep["constants"]["IDENT_ULP_OK"] == R.IDENT_ULP_OK and "LOGIT_MATCH_RTOL" in rep["constants"]


def test_nonfinite_is_stop(tmp_path):
    rng = np.random.default_rng(4)
    hin, ys, gs, out = _make_block(rng, massive=False)
    out = out.copy()
    out[0, 0, 0] = np.nan
    d = {}
    _put(d, "dit_b0", hin, ys, gs, out)
    p = str(tmp_path / "nan.safetensors")
    save_file(d, p)
    assert R.run(p, str(tmp_path / "o"))["blocks"][0]["fp32_identity_verdict"] == "STOP"


def test_logit_asymmetric_stop(golden, tmp_path):
    path, _ = golden
    rep0 = R.run(path, str(tmp_path / "a"))
    mx, mn = rep0["logit_b25_attn1"]["max"], rep0["logit_b25_attn1"]["min"]
    meta = tmp_path / "m.json"
    # running が M0 より小さい = M0 が超過 → STOP (推定誤り)
    meta.write_text(json.dumps({"attn_logit": {"dit/block25_attn1_logit": {"max": mx - 0.5, "min": mn}}}), encoding="utf-8")
    assert R.run(path, str(tmp_path / "b"), str(meta))["verdict"]["p6"] == "STOP"
    # min 側の超過 (M0_min < running_min) も STOP
    meta.write_text(json.dumps({"attn_logit": {"dit/block25_attn1_logit": {"max": mx, "min": mn + 0.5}}}), encoding="utf-8")
    assert R.run(path, str(tmp_path / "c"), str(meta))["verdict"]["p6"] == "STOP"


# ================= A2-2 U0: massive 添字の全件保存・旧 ruler との比較 =================
def test_massive_token_idx_is_not_truncated_at_64(tmp_path):
    from safetensors.numpy import save_file
    rng = np.random.default_rng(5)
    s, c = 300, 16
    hin = rng.standard_normal((1, s, c)).astype(np.float32)
    big = list(range(0, 300, 3))[:90]                       # 90 token (> 64) を massive にする
    hin[0, big, 0] = 5000.0
    ys = {n: rng.standard_normal((1, s, c)).astype(np.float32) for n in R.BRANCHES}
    gs = {n: rng.standard_normal((1, 1, c)).astype(np.float32) for n in R.BRANCHES}
    out = hin.astype(np.float64)
    for n in R.BRANCHES:
        out = out + gs[n].astype(np.float64) * ys[n].astype(np.float64)
    d = {}
    _put(d, "dit_b0", hin, ys, gs, out.astype(np.float32))
    p = str(tmp_path / "g.safetensors")
    save_file(d, p)
    r = R.analyze_block(R.Golden(p), 0)
    assert r["massive"]["n_massive"] == 90 and r["massive"]["massive_token_idx"] == big


def test_compare_reports_ignores_only_truncated_massive_idx():
    old = {"a": {"x": 1.5, "massive": {"n_massive": 70, "massive_token_idx": list(range(64))}}, "l": [1.0, {"y": float("nan")}]}
    new = {"a": {"x": 1.5, "massive": {"n_massive": 70, "massive_token_idx": list(range(70))}}, "l": [1.0, {"y": float("nan")}]}
    new["a"]["x"] = 1.5
    assert R.compare_reports(new, old) == []
    new2 = json.loads(json.dumps(new))
    new2["a"]["x"] = 1.5000001
    assert R.compare_reports(new2, old) and R.compare_reports(new2, old, rtol=1e-6) == []
    new3 = json.loads(json.dumps(new))
    new3["a"]["massive"]["massive_token_idx"] = list(range(1, 71))                   # 旧版の先頭と不一致
    assert R.compare_reports(new3, old)
    new4 = json.loads(json.dumps(new))
    new4["a"]["massive"]["massive_token_idx"] = list(range(64))                      # 全件でない (n_massive=70)
    assert any("全件でない" in x for x in R.compare_reports(new4, old))
    new5 = json.loads(json.dumps(new))
    new5["extra"] = 1
    assert any("キーが" in x for x in R.compare_reports(new5, old))


def test_new_ruler_equals_old_except_idx_via_cli(golden, tmp_path, monkeypatch):
    path, _ = golden
    R.run(path, str(tmp_path / "old"))
    # 旧版 (添字 [:64] 切り詰め) を模す: n_massive <= 64 なので同一。別ディレクトリに作り直して --compare-with で比較
    monkeypatch.setattr(sys, "argv", ["x", "--golden", path, "--out-dir", str(tmp_path / "new"),
                                      "--compare-with", str(tmp_path / "old" / "ruler.json")])
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == 0
    d = json.load(open(tmp_path / "old" / "ruler.json", encoding="utf-8"))
    d["blocks"][0]["fp32_identity"]["rel_l2"] *= 2                                  # 添字以外の差があれば exit 1
    json.dump(d, open(tmp_path / "old" / "ruler_bad.json", "w", encoding="utf-8"))
    monkeypatch.setattr(sys, "argv", ["x", "--golden", path, "--out-dir", str(tmp_path / "new2"),
                                      "--compare-with", str(tmp_path / "old" / "ruler_bad.json")])
    with pytest.raises(SystemExit) as e2:
        R.main()
    assert e2.value.code == 1


# ================= U0 レビュー是正: --compare-with と出力先の同一・既存 ruler の上書き =================
def test_compare_with_same_as_out_dir_ruler_is_refused_and_old_survives(golden, tmp_path, monkeypatch):
    path, _ = golden
    out = tmp_path / "o"
    R.run(path, str(out))
    old_bytes = (out / "ruler.json").read_bytes()
    argv = ["x", "--golden", path, "--out-dir", str(out), "--compare-with", str(out / "ruler.json"), "--overwrite"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == 2                                                         # 比較先 = 出力先は拒否 (--overwrite があっても)
    assert (out / "ruler.json").read_bytes() == old_bytes                            # 旧版は消えない・上書きされない
    # 相対・別名で同じファイルを指しても拒否 (samefile)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--golden", path, "--out-dir", "o", "--compare-with", os.path.join("o", "..", "o", "ruler.json")])
    with pytest.raises(SystemExit) as e2:
        R.main()
    assert e2.value.code == 2 and (out / "ruler.json").read_bytes() == old_bytes


def test_existing_ruler_output_is_not_overwritten_without_flag(golden, tmp_path, monkeypatch):
    path, _ = golden
    out = tmp_path / "o"
    R.run(path, str(out))
    old_bytes = (out / "ruler.json").read_bytes()
    with pytest.raises(FileExistsError):
        R.run(path, str(out))
    monkeypatch.setattr(sys, "argv", ["x", "--golden", path, "--out-dir", str(out)])
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == 2 and (out / "ruler.json").read_bytes() == old_bytes
    R.run(path, str(out), overwrite=True)                                            # 明示フラグなら可 (決定的なので同一内容)
    assert (out / "ruler.json").read_bytes() == old_bytes


def test_compare_with_reads_old_before_run_and_detects_difference_in_other_dir(golden, tmp_path, monkeypatch):
    path, _ = golden
    R.run(path, str(tmp_path / "old"))
    d = json.load(open(tmp_path / "old" / "ruler.json", encoding="utf-8"))
    d["blocks"][0]["fp32_identity"]["rel_l2"] *= 3
    json.dump(d, open(tmp_path / "old" / "ruler_changed.json", "w", encoding="utf-8"))
    monkeypatch.setattr(sys, "argv", ["x", "--golden", path, "--out-dir", str(tmp_path / "new"),
                                      "--compare-with", str(tmp_path / "old" / "ruler_changed.json")])
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == 1                                                         # 本当に差があれば検出する (自分と比べて素通りしない)
