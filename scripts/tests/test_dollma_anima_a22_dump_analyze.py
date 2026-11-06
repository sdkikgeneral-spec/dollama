# -*- coding: utf-8 -*-
"""dollma_anima_a22_dump_analyze.py のテスト (小さな合成データのみ・torch 非依存)。

実行: python -m pytest scripts/tests/test_dollma_anima_a22_dump_analyze.py -q
"""
import hashlib
import json
import math
import os
import struct
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import dollma_anima_a22_dump_analyze as A


# ----------------------------------------------------------------
# 合成ファイルの書き出し (safetensors 形式を手で書く・ライブラリ非依存)
# ----------------------------------------------------------------
def write_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for k, a in tensors.items():
        a = np.ascontiguousarray(a, dtype=np.float32)
        b = a.astype("<f4").tobytes()
        header[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hj = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def identity_table(S):
    """t 軸 (d%64 < 22) は cos=1/sin=0 の恒等、h/w 軸は位置依存の角度を持つ表。"""
    d = np.arange(A.DH)
    ang = np.outer(np.arange(S, dtype=np.float64) + 0.5, 0.3 + 0.01 * (d % 64))
    ang[:, (d % 64) < A.ROPE_END_T] = 0.0
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


# ----------------------------------------------------------------
# r の定義
# ----------------------------------------------------------------
def test_ulp16_matches_hand_values():
    xs = np.array([1.0, 1.5, 2.0, -3.0, 0.0, 2.0 ** -14, 2.0 ** -15, 65504.0, np.inf, np.nan])
    got = A.ulp16(xs)
    exp = [2.0 ** -10, 2.0 ** -10, 2.0 ** -9, 2.0 ** -9, 2.0 ** -24, 2.0 ** -24, 2.0 ** -24, 32.0, np.inf, np.inf]
    assert list(got) == exp


def test_r_hand_calculation():
    # 模擬 y=1.0・相方 0 -> pair_norm=1・ulp16(1)=2^-10。C++ は 1+2^-10 (1 ulp 上)。
    sim = np.array([1.0, 0.0], dtype=np.float32)
    cpp = np.array([1.0 + 2.0 ** -10, 0.0], dtype=np.float16)
    pn = A.rope_pair_norm(sim, sim[::-1])
    r, diff, fin = A.r_elements(cpp, sim, pn)
    assert diff[0] == 2.0 ** -10
    assert r[0] == pytest.approx(1.0 / (1.0 + math.sqrt(2.0)), rel=0, abs=1e-15)
    # 相方側 (y_sim=0): 分母 = sqrt2*2^-10 + 2^-24・差 0 -> r=0
    assert r[1] == 0.0
    # 3 ulp ずれ・pair_norm=3 (ulp 2^-9)・y=3 (ulp 2^-9): r = 3*2^-9 / ((sqrt2+1)*2^-9)
    r2, _, _ = A.r_elements(np.array([3.0 + 3 * 2.0 ** -9], np.float16), np.array([3.0], np.float32), np.array([3.0]))
    assert r2[0] == pytest.approx(3.0 / (1.0 + math.sqrt(2.0)), abs=1e-12)
    # r_ratio 低水準版の境界 (anima_parity_common.hpp の r_ratio と同じ式)
    assert A.r_ratio(4 * (math.sqrt(2.0) + 1) * 2.0 ** -10, 1.0, 1.0) == pytest.approx(4.0, abs=1e-12)


def test_r_nonfinite_rules():
    # 同じ非有限 -> 0・違う -> inf (r_element と同じ)
    cpp = np.array([np.inf, np.nan, np.inf, 1.0], dtype=np.float16)
    sim = np.array([np.inf, np.nan, -np.inf, np.nan], dtype=np.float32)
    r, _, fin = A.r_elements(cpp, sim, np.ones(4))
    assert list(r) == [0.0, 0.0, np.inf, np.inf]
    assert not fin.any()


def test_axis_of_d():
    ax = A.axis_of_d(np.arange(128))
    assert (ax[:22] == 0).all() and (ax[22:43] == 1).all() and (ax[43:64] == 2).all()
    assert (ax[64:] == ax[:64]).all()


# ----------------------------------------------------------------
# 集計
# ----------------------------------------------------------------
def test_bin_counts_edges_and_fracs():
    v = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.69, 0.7, 1.0])
    g = np.array([1, 0, 1, 0, 0, 0, 1, 1], dtype=bool)
    rows = A.bin_counts(v, A.SIN_EDGES, {"g1": g})
    assert [r["n"] for r in rows] == [2, 2, 2, 2]
    assert [r["g1"] for r in rows] == [1, 1, 0, 2]
    assert rows[3]["g1_frac"] == 0.5
    assert rows[0]["elem_frac"] == 0.25


def test_log2_hist():
    h = A.log2_hist(np.array([0.0, 1.0, 1.5, 2.0, 0.25, np.inf]))
    assert h["zero"] == 1 and h["nonfinite"] == 1
    assert h["bins"] == {"-2": 1, "0": 2, "1": 1}


def test_binned_stat_and_quantiles():
    rows = A.binned_stat(np.array([0.5, 0.6, 5.0]), (0.0, 1.0, math.inf), np.array([1.0, 3.0, 10.0]))
    assert rows[0]["n"] == 2 and rows[0]["absdiff_median"] == 2.0
    assert rows[1]["n"] == 1 and rows[1]["absdiff_max"] == 10.0
    q = A.quantiles(np.array([1.0, 2.0, np.nan]))
    assert q["n"] == 3 and q["n_nonfinite"] == 1 and q["max"] == 2.0


def test_bimodality_coefficient_separates():
    rng = np.random.default_rng(0)
    uni = rng.normal(0, 1, 4000)
    bi = np.concatenate([rng.normal(-5, 0.5, 2000), rng.normal(5, 0.5, 2000)])
    assert A.bimodality_coefficient(bi) > A.bimodality_coefficient(uni)


# ----------------------------------------------------------------
# t 軸 (恒等) の扱いと analyze_tensor
# ----------------------------------------------------------------
def _make_case(H=2, S=8, seed=1):
    rng = np.random.default_rng(seed)
    sim = rng.normal(0, 1, (H, S, A.DH)).astype(np.float32)
    cpp = sim.astype(np.float16)  # RNE 丸め = r 小
    return sim, cpp


def test_t_axis_counted_separately():
    H, S = 2, 8
    sim, cpp = _make_case(H, S)
    rcos, rsin = identity_table(S)
    # t 軸 (d=3) に大きな差を入れる -> t 軸の |sin|=0 bin に入り、h/w の集計には入らない
    cpp = cpp.copy()
    cpp[0, 1, 3] = np.float16(float(sim[0, 1, 3]) + 0.5)
    res = A.analyze_tensor(cpp, sim, rcos, rsin)
    assert res["n_gt4"] == 1
    pc = res["pred_c"]
    assert pc["t_axis_table_nonidentity"] == 0
    assert pc["t"][0]["g4"] == 1 and sum(r["g4"] for r in pc["t"]) == 1
    assert sum(r["g4"] for r in pc["hw"]) == 0
    assert pc["t"][0]["n"] == H * S * 44  # t 軸は 22 x 2 列・全部 sin=0
    assert res["pred_d"]["axis_totals"]["t"]["g4"] == 1
    assert res["pred_d"]["per_pair"][3]["g4_lo"] == 1
    it = res["gt4_elements"]["items"][0]
    assert (it["h"], it["s"], it["d"], it["axis"]) == (0, 1, 3, "t")
    # 表の t 列を崩すと非恒等として数える
    rsin2 = rsin.copy()
    rsin2[2, 5] = 0.1
    assert A.analyze_tensor(cpp, sim, rcos, rsin2)["pred_c"]["t_axis_table_nonidentity"] == 1


def test_pred_a_tiny_and_partner():
    H, S = 1, 2
    sim = np.ones((H, S, A.DH), dtype=np.float32)
    sim[0, 0, 30] = 1e-3   # tiny 要素 (h 軸)
    sim[0, 0, 94] = 1e-3   # その相方 (30+64) も tiny
    cpp = sim.astype(np.float16)
    cpp[0, 0, 30] = np.float16(1e-3 + 1e-4)
    rcos, rsin = identity_table(S)
    res = A.analyze_tensor(cpp, sim, rcos, rsin)
    assert res["n_gt4"] == 1
    e = res["pred_a"]["gt4"]
    assert e["all_both_le_tiny"] is True
    rms = math.sqrt((126 + 2 * 1e-6) / 128)
    assert e["self_rel"]["max"] == pytest.approx(float(np.float32(1e-3)) / rms, rel=1e-6)
    assert e["partner_rel"]["max"] == pytest.approx(float(np.float32(1e-3)) / rms, rel=1e-6)
    # r>4 を含む行は 1 行・その行は行 max|Δ| が最大
    rb = res["pred_b"]["rows_gt4"]
    assert rb["rows_with"] == 1 and rb["row_max_rank"]["max"] == 1.0


def test_hw_local_index_alignment():
    H, S = 1, 4
    sim, cpp = _make_case(H, S, seed=3)
    rcos, rsin = identity_table(S)
    cpp = cpp.copy()
    cpp[0, 0, 22] = np.float16(float(sim[0, 0, 22]) + 0.5)  # h の i=0
    cpp[0, 0, 43 + 64] = np.float16(float(sim[0, 0, 43 + 64]) + 0.5)  # w の i=0 (後半)
    res = A.analyze_tensor(cpp, sim, rcos, rsin)
    row0 = res["pred_d"]["hw_by_local_index"][0]
    assert (row0["h_pair"], row0["w_pair"], row0["h_g4"], row0["w_g4"]) == (22, 43, 1, 1)
    assert res["pred_d"]["per_pair"][43]["g4_hi"] == 1
    assert len(res["pred_d"]["hw_by_local_index"]) == 21


# ----------------------------------------------------------------
# index.json の読み取りと end-to-end
# ----------------------------------------------------------------
def _write_dump(d, name, arr, dtype):
    raw = np.ascontiguousarray(arr).astype(np.dtype(dtype).newbyteorder("<")).tobytes()
    fn = name + ".bin"
    with open(os.path.join(d, fn), "wb") as f:
        f.write(raw)
    return {"name": name, "file": fn, "dtype": dtype, "shape": list(arr.shape), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()}


def test_load_dump_index_and_errors(tmp_path):
    d = str(tmp_path)
    a = np.zeros((2, 4, 128), dtype=np.float16)
    ents = [_write_dump(d, "b0_cond_attn1_q_roped_cpp", a, "float16"),
            _write_dump(d, "b0_cond_attn1_q_roped_a_lib", a, "float16"),
            _write_dump(d, "b15_uncond_attn1_k_roped_cpp", a, "float16"),
            _write_dump(d, "b0_cond_chained_f32out_attn1_y", np.zeros((4, 8), np.float32), "float32")]
    with open(os.path.join(d, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"byte_order": "little", "schema": "anima_a22_dump_v1", "entries": ents}, f)
    idx = A.load_dump_index(d)
    assert idx["targets"] == {(0, "cond", "q"): "b0_cond_attn1_q_roped_cpp", (15, "uncond", "k"): "b15_uncond_attn1_k_roped_cpp"}
    got = A.read_dump(d, idx["entries"]["b0_cond_attn1_q_roped_cpp"])
    assert got.dtype == np.float16 and got.shape == (2, 4, 128)
    # sha 不一致は例外
    bad = dict(idx["entries"]["b0_cond_attn1_q_roped_cpp"], sha256="0" * 64)
    with pytest.raises(ValueError):
        A.read_dump(d, bad)
    # bytes 不整合は例外
    ents[0] = dict(ents[0], bytes=1)
    with open(os.path.join(d, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"byte_order": "little", "entries": ents}, f)
    with pytest.raises(ValueError):
        A.load_dump_index(d)


def test_real_index_copy_parses():
    # docs に置いた研究機の index.json 写し (name/dtype/shape) が読めること
    p = os.path.join(os.path.dirname(_SCRIPTS), "docs", "logs", "anima-a2", "a22", "diag", "dump_index.json")
    if not os.path.exists(p):
        pytest.skip("dump_index.json の写しが無い")
    with open(p, "r", encoding="utf-8") as f:
        j = json.load(f)
    tmp = {e["name"]: e for e in j["entries"]}
    n = 0
    for name, e in tmp.items():
        m = A.DUMP_RE.match(name)
        if m:
            n += 1
            assert e["dtype"] == "float16" and e["shape"] == [16, 4096, 128]
    assert n == 16  # 4 block x 2 phase x q/k


def _build_e2e(root, H=2, S=4, slim_rope=True, golden_sin_bump=False):
    """合成の dump / slim (cond・uncond) / golden を作り、パスを返す。"""
    dump = root / "dump"
    slim = root / "slim"
    slim_u = root / "slim_u"
    for p in (dump, slim, slim_u):
        p.mkdir()
    rcos, rsin = identity_table(S)
    ents = []
    for ph, sd in (("cond", slim), ("uncond", slim_u)):
        tensors = {"dit_rope_cos_f32": rcos, "dit_rope_sin_f32": rsin} if slim_rope else {}
        for qk in ("q", "k"):
            sim, cpp = _make_case(H, S, seed=7 if qk == "q" else 8)
            if ph == "cond" and qk == "q":
                cpp = cpp.copy()
                cpp[1, 2, 50] = np.float16(float(sim[1, 2, 50]) + 0.25)
            tensors[f"sim_scheme_f32out_attn1_{qk}_roped"] = sim.reshape(1, H, S, A.DH)
            tensors[f"sim_scheme_f16out_attn1_{qk}_roped"] = sim.reshape(1, H, S, A.DH)
            nm = f"b0_{ph}_attn1_{qk}_roped_cpp"
            ents.append(_write_dump(str(dump), nm, cpp, "float16"))
            ents.append(_write_dump(str(dump), f"b0_{ph}_attn1_{qk}_roped_a_lib", cpp, "float16"))
        write_safetensors(str(sd / "block0.safetensors"), tensors)
        tsha = {k: {"sha256": hashlib.sha256(np.ascontiguousarray(v, dtype=np.float32).tobytes()).hexdigest()}
                for k, v in tensors.items()}
        with open(sd / "manifest.json", "w", encoding="utf-8") as f:
            json.dump({"status": "VALID", "capture_phase": ph,
                       "files": {"block0": {"file": "block0.safetensors", "tensors": tsha}}}, f)
    with open(dump / "index.json", "w", encoding="utf-8") as f:
        json.dump({"byte_order": "little", "schema": "anima_a22_dump_v1", "entries": ents}, f)
    gold = root / "golden.safetensors"
    gsin = rsin.copy()
    if golden_sin_bump:
        gsin[1, 30] = np.nextafter(gsin[1, 30], np.float32(2.0))
    write_safetensors(str(gold), {"dit_rope_cos_f32": rcos.reshape(1, 1, S, A.DH), "dit_rope_sin_f32": gsin.reshape(1, 1, S, A.DH)})
    return dump, slim, slim_u, gold


def _argv(root, dump, slim, slim_u, gold):
    return ["--dump-dir", str(dump), "--slim", str(slim), "--slim-u", str(slim_u), "--golden", str(gold),
            "--out-json", str(root / "o.json"), "--out-txt", str(root / "o.txt")]


def test_end_to_end(tmp_path):
    dump, slim, slim_u, gold = _build_e2e(tmp_path)
    rc = A.main(_argv(tmp_path, dump, slim, slim_u, gold))
    assert rc == 0
    rep = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))
    assert sorted(rep["results"]) == ["b0_cond_k", "b0_cond_q", "b0_uncond_k", "b0_uncond_q"]
    r = rep["results"]["b0_cond_q"]
    assert r["n_gt4"] == 1 and r["variants_bit_equal_cpp"] == {"a_lib": True}
    assert r["sim_f32out_equals_f16out"] is True and r["rope_source"].startswith("golden")
    assert r["rope_golden_equal_slim"] is True
    assert r["gt4_elements"]["items"][0]["axis"] == "w"
    assert rep["results"]["b0_uncond_k"]["n_gt4"] == 0
    txt = (tmp_path / "o.txt").read_text(encoding="utf-8")
    assert "=== b0_cond_q ===" in txt and "(c) hw:" in txt


def test_slim_phase_swapped_raises(tmp_path):
    # --slim と --slim-u を取り違えたら capture_phase 照合で例外
    dump, slim, slim_u, gold = _build_e2e(tmp_path)
    with pytest.raises(ValueError, match="capture_phase"):
        A.main(_argv(tmp_path, dump, slim_u, slim, gold))


def test_slim_manifest_rules(tmp_path):
    def mk(name, **kw):
        d = tmp_path / name
        d.mkdir()
        j = {"status": "VALID", "files": {"block0": {"file": "block0.safetensors", "tensors": {}}}}
        j.update(kw)
        (d / "manifest.json").write_text(json.dumps(j), encoding="utf-8")
        return str(d)
    nocp = mk("nocp")
    assert 0 in A.load_slim_manifest(nocp, "cond")  # cond は capture_phase 欠落を許容
    with pytest.raises(ValueError):
        A.load_slim_manifest(nocp, "uncond")
    with pytest.raises(ValueError):
        A.load_slim_manifest(mk("smoke", smoke=True, capture_phase="cond"), "cond")
    with pytest.raises(ValueError):
        A.load_slim_manifest(mk("partial", partial=True, capture_phase="cond"), "cond")
    with pytest.raises(ValueError):
        A.load_slim_manifest(mk("inv", status="INVALID.x", capture_phase="cond"), "cond")


def test_sim_sha_missing_raises(tmp_path):
    dump, slim, slim_u, gold = _build_e2e(tmp_path)
    mp = slim / "manifest.json"
    j = json.loads(mp.read_text(encoding="utf-8"))
    del j["files"]["block0"]["tensors"]["sim_scheme_f16out_attn1_q_roped"]
    mp.write_text(json.dumps(j), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        A.main(_argv(tmp_path, dump, slim, slim_u, gold))


def test_golden_rope_mismatch_uses_slim(tmp_path):
    dump, slim, slim_u, gold = _build_e2e(tmp_path, golden_sin_bump=True)
    assert A.main(_argv(tmp_path, dump, slim, slim_u, gold)) == 0
    rep = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))
    r = rep["results"]["b0_cond_q"]
    assert r["rope_golden_equal_slim"] is False and r["rope_source"].startswith("slim:cond:block0")
    assert "[warn]" in (tmp_path / "o.txt").read_text(encoding="utf-8")


def test_golden_used_when_slim_has_no_rope(tmp_path):
    dump, slim, slim_u, gold = _build_e2e(tmp_path, slim_rope=False)
    assert A.main(_argv(tmp_path, dump, slim, slim_u, gold)) == 0
    r = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))["results"]["b0_cond_q"]
    assert r["rope_source"] == "golden" and r["rope_golden_equal_slim"] is None
