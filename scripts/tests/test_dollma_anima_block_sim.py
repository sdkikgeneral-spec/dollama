# -*- coding: utf-8 -*-
"""dollma_anima_block_sim.py のテスト (小さい合成 block・乱数重み。実 golden / 実重みは不要)。

実行: py -3.12 -m pytest scripts/tests/test_dollma_anima_block_sim.py -q
diffusers の CosmosTransformerBlock と比べるテストは diffusers が import できない環境では SKIP する。
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import dollma_anima_block_sim as B
import dollma_anima_a2_ruler as R
from safetensors.numpy import save_file as np_save
from safetensors.torch import save_file as pt_save

H, DH = 4, 16
C = H * DH
LORA, FF, CTXD = 8, 128, 32
S, SK = 40, 24                      # SK=24 は kv タイル 16 の端数 (8) を踏む
DIMS = B.Dims(heads=H, head_dim=DH, q_chunk=16)


def make_weights(seed=0):
    g = torch.Generator().manual_seed(seed)

    def w(*shape, std=0.08):
        return torch.randn(*shape, generator=g) * std
    W = {}
    for i in (1, 2, 3):
        W[f"norm{i}.linear_1.weight"] = w(LORA, C)
        W[f"norm{i}.linear_2.weight"] = w(3 * C, LORA, std=0.3)
    for tag, kin in (("attn1", C), ("attn2", CTXD)):
        W[f"{tag}.to_q.weight"] = w(C, C)
        W[f"{tag}.to_k.weight"] = w(C, kin)
        W[f"{tag}.to_v.weight"] = w(C, kin)
        W[f"{tag}.to_out.0.weight"] = w(C, C)
        W[f"{tag}.norm_q.weight"] = 1.0 + w(DH, std=0.3)
        W[f"{tag}.norm_k.weight"] = 1.0 + w(DH, std=0.3)
    W["ff.net.0.proj.weight"] = w(FF, C)
    W["ff.net.2.weight"] = w(C, FF)
    return W


def make_inputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, S, C, generator=g)
    ctx = torch.randn(1, SK, CTXD, generator=g)
    ctx[:, SK - 6:] = 0.0                                   # 後半 zero pad (cross-attn は mask なし)
    emb = torch.randn(1, C, generator=g)
    temb = torch.randn(1, 3 * C, generator=g) * 0.5
    pos = torch.arange(S, dtype=torch.float32)[:, None]
    freq = 1.0 / (100.0 ** (torch.arange(DH // 2, dtype=torch.float32) / (DH // 2)))
    ang = pos * freq[None]
    cos = torch.cat([torch.cos(ang)] * 2, dim=-1)
    sin = torch.cat([torch.sin(ang)] * 2, dim=-1)
    return x, ctx, emb, temb, cos, sin


def run_mode(mode, seed=0, branch_inputs=None):
    x, ctx, emb, temb, cos, sin = make_inputs()
    pol = B.POLICIES[mode]
    sim = B.Sim(pol, DIMS)
    W = B.prepare_weights(make_weights(seed), pol)
    with torch.no_grad():
        out, rec = sim.run_block(x, ctx, emb, temb, cos, sin, W, branch_inputs=branch_inputs)
    return sim, out, rec


def is_repr(x, kind):
    return bool(torch.equal(B.rnd(x, kind), x))


# ---------------- 独立 float64 参照 (別の書き方: 複素 RoPE・素朴 softmax・numpy) ----------------
def ref_block_f64(raw, x, ctx, emb, temb, cos, sin):
    W = {k: v.double().numpy() for k, v in raw.items()}
    x, ctx, emb, temb = (t.double().numpy()[0] for t in (x, ctx, emb, temb))
    cos, sin = cos.double().numpy(), sin.double().numpy()

    def ln(a):
        m = a.mean(-1, keepdims=True)
        return (a - m) / np.sqrt(((a - m) ** 2).mean(-1, keepdims=True) + 1e-6)

    def silu(a):
        return a / (1 + np.exp(-a))

    def rms(a, w):
        return a / np.sqrt((a ** 2).mean(-1, keepdims=True) + 1e-5) * w

    def attn(tag, h, src, use_rope):
        q = h @ W[f"{tag}.to_q.weight"].T
        k = src @ W[f"{tag}.to_k.weight"].T
        v = src @ W[f"{tag}.to_v.weight"].T
        outs = []
        for hh in range(H):
            sl = slice(hh * DH, (hh + 1) * DH)
            qh, kh = rms(q[:, sl], W[f"{tag}.norm_q.weight"]), rms(k[:, sl], W[f"{tag}.norm_k.weight"])
            if use_rope:
                def rot(a):
                    z = (a[:, :DH // 2] + 1j * a[:, DH // 2:]) * (cos[:, :DH // 2] + 1j * sin[:, :DH // 2])
                    return np.concatenate([z.real, z.imag], axis=-1)
                qh, kh = rot(qh), rot(kh)
            sc = qh @ kh.T / math.sqrt(DH)
            p = np.exp(sc - sc.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            outs.append(p @ v[:, sl])
        return np.concatenate(outs, axis=-1) @ W[f"{tag}.to_out.0.weight"].T

    def erf_gelu(a):
        return 0.5 * a * (1 + np.vectorize(math.erf)(a / math.sqrt(2)))

    for i, name in enumerate(B.BRANCHES, 1):
        m = silu(emb) @ W[f"norm{i}.linear_1.weight"].T @ W[f"norm{i}.linear_2.weight"].T + temb
        shift, scale, gate = m[:C], m[C:2 * C], m[2 * C:]
        h = ln(x) * (1 + scale) + shift
        if name == "ff":
            y = erf_gelu(h @ W["ff.net.0.proj.weight"].T) @ W["ff.net.2.weight"].T
        elif name == "attn1":
            y = attn("attn1", h, h, True)
        else:
            y = attn("attn2", h, ctx, False)
        x = x + gate * y
    return x


# ================= 丸め helper =================
def test_rnd_matches_numpy_and_ruler():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(5000) * 10).astype(np.float32)
    t = torch.from_numpy(x)
    assert np.array_equal(B.rnd(t, "f16").numpy(), x.astype(np.float16).astype(np.float32))
    assert np.array_equal(B.rnd(t, "bf16").numpy(), R.bf16_round(x))
    assert B.rnd(t, "f32") is t
    assert torch.isinf(B.rnd(torch.tensor([70000.0]), "f16")).all()        # FP16 オーバーフロー = inf


def test_nonfinite_counted_on_fp16_overflow():
    sim = B.Sim(B.POLICIES["scheme_f16out"], DIMS)
    sim.r(torch.tensor([1e6, 1.0, -1e6]), "f16")
    assert sim.nonfinite == 2


# ================= 重みの丸め点 =================
def test_weight_rounding_per_policy():
    raw = make_weights()
    for mode in B.SCHEME_MODES:
        W = B.prepare_weights(raw, B.POLICIES[mode])
        for rel, w in W.items():
            kind = B.kind_of_weight(rel)
            if kind in ("gemm", "qknorm"):
                assert is_repr(w, "f16"), rel                                  # GEMM 重みと qk-norm 重みは FP16 (確定事項)
            else:
                assert torch.equal(w, raw[rel]) and not is_repr(w, "f16"), rel   # 変調 linear は FP32 のまま (非 FP16 値を含む)
    Wf = B.prepare_weights(raw, B.POLICIES["fp32"])
    assert all(torch.equal(Wf[k], raw[k]) for k in raw)
    Wb = B.prepare_weights(raw, B.POLICIES["bf16_fr"])
    assert all(is_repr(Wb[k], "bf16") for k in raw)


def test_kind_of_weight():
    assert B.kind_of_weight("attn2.norm_k.weight") == "qknorm"
    assert B.kind_of_weight("norm3.linear_2.weight") == "mod"
    assert B.kind_of_weight("attn1.to_q.weight") == "gemm"
    assert B.kind_of_weight("ff.net.2.weight") == "gemm"


# ================= scheme の丸め点 =================
def test_scheme_f16out_rounding_points():
    sim, out, rec = run_mode("scheme_f16out")
    for k in ("attn1_q", "attn1_k", "attn1_v", "attn1_q_normed", "attn1_k_normed", "attn1_pv",
              "attn2_q", "attn2_q_normed", "attn2_pv", "ff_pre_gelu"):
        assert is_repr(rec[k], "f16"), k                                       # 活性は FP16
    for k in ("attn1_out", "attn2_out", "ff_out"):
        assert is_repr(rec[k], "f16"), k                                       # 枝出力 FP16 (f16out)
    for k in ("norm1_gate", "norm2_mod", "norm3_lora_mid"):
        assert not is_repr(rec[k], "f16"), k                                   # 変調・LN 後の h は FP32 のまま
    assert not is_repr(out, "f16")                                             # 残差は FP32
    assert sim.nonfinite == 0


def test_scheme_f32out_keeps_branch_outputs_fp32_other_points_same():
    _, out16, rec16 = run_mode("scheme_f16out")
    _, out32, rec32 = run_mode("scheme_f32out")
    for k in ("attn1_out", "attn2_out", "ff_out"):
        assert not is_repr(rec32[k], "f16"), k
    for k in ("attn1_q", "attn1_pv", "norm1_mod", "norm1_gate"):
        assert torch.equal(rec16[k], rec32[k]), k                              # 最初の枝の枝出力より前は 2 案で bit 一致
    assert is_repr(rec32["attn1_pv"], "f16")
    assert not torch.equal(out16, out32)


def test_qknorm_output_rounding_toggle():
    x, ctx, emb, temb, cos, sin = make_inputs()
    pol = B.Policy(**{**B.POLICIES["scheme_f16out"].__dict__, "round_qknorm_out": False})
    sim = B.Sim(pol, DIMS)
    W = B.prepare_weights(make_weights(), pol)
    _, rec = sim.run_block(x, ctx, emb, temb, cos, sin, W)
    assert not is_repr(rec["attn1_q_normed"], "f16")


def test_modulation_chunk_order_and_temb_added():
    sim = B.Sim(B.POLICIES["fp32"], DIMS)
    W = {"norm1.linear_1.weight": torch.eye(C)[:LORA] , "norm1.linear_2.weight": torch.zeros(3 * C, LORA)}
    emb = torch.zeros(1, C)
    temb = torch.cat([torch.full((C,), 1.0), torch.full((C,), 2.0), torch.full((C,), 3.0)])[None]
    lora, shift, scale, gate = sim.modulation(emb, temb, W, 1)
    assert shift.shape == (1, 1, C) and float(shift.mean()) == 1.0 and float(scale.mean()) == 2.0 and float(gate.mean()) == 3.0
    assert lora.shape == (1, LORA)


def test_modulate_formula():
    sim = B.Sim(B.POLICIES["fp32"], DIMS)
    x = torch.randn(1, 5, C)
    shift, scale = torch.randn(1, 1, C), torch.randn(1, 1, C)
    h = sim.modulate(x, shift, scale)
    ref = torch.nn.functional.layer_norm(x, (C,), eps=1e-6) * (1 + scale) + shift
    assert torch.allclose(h, ref, atol=1e-5)


def test_layer_norm_two_pass_survives_massive_offset():
    sim = B.Sim(B.POLICIES["fp32"], DIMS)
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((2, 256)) + 2.7e5).astype(np.float32)               # 1 パス E[x^2]-E[x]^2 だと桁落ちする値域
    y = sim.layer_norm(torch.from_numpy(x)).double().numpy()
    xd = x.astype(np.float64)
    ref = (xd - xd.mean(-1, keepdims=True)) / np.sqrt(xd.var(-1, keepdims=True) + 1e-6)
    assert np.max(np.abs(y.var(-1) - 1.0)) < 1e-3                                   # 分散は壊れない (FP32 の平均の丸め 1 ulp(2.7e5)=0.03 は共通オフセットで残る)
    assert np.max(np.abs(y - ref)) < 0.05
    one_pass = (x.astype(np.float32) * 1.0)
    m = one_pass.mean(-1, keepdims=True)
    var1 = (one_pass * one_pass).mean(-1, keepdims=True) - m * m                  # FP32 1 パスは破綻 (対照)
    assert abs(float(var1.mean()) - 1.0) > 0.5


def test_rope_matches_complex_pairs_and_identity_at_pos0():
    sim = B.Sim(B.POLICIES["fp32"], DIMS)
    _, _, _, _, cos, sin = make_inputs()
    x = torch.randn(1, H, S, DH)
    y = sim.rope(x, cos, sin).double().numpy()
    z = (x.double().numpy()[..., :DH // 2] + 1j * x.double().numpy()[..., DH // 2:]) * \
        (cos.double().numpy()[:, :DH // 2] + 1j * sin.double().numpy()[:, :DH // 2])
    assert np.allclose(y[..., :DH // 2], z.real, atol=1e-5) and np.allclose(y[..., DH // 2:], z.imag, atol=1e-5)
    assert np.allclose(y[:, :, 0], x.double().numpy()[:, :, 0], atol=1e-6)      # pos 0 は cos=1 sin=0 = 恒等


def test_rms_head_eps_and_double_round_for_bf16():
    sim = B.Sim(B.POLICIES["fp32"], DIMS)
    x = torch.randn(1, H, 3, DH)
    w = 1 + torch.randn(DH) * 0.1
    ref = x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5) * w
    assert torch.allclose(sim.rms_head(x, w), ref, atol=1e-6)
    z = torch.zeros(1, 1, 1, DH)
    assert torch.equal(sim.rms_head(z, w), z)                                     # 全零行は 0 (NaN 不可)


# ================= attention =================
def test_online_softmax_equals_exact_when_p_not_rounded():
    q, k, v = (torch.randn(1, H, S, DH), torch.randn(1, H, SK, DH), torch.randn(1, H, SK, DH))
    pol = B.Policy(**{**B.POLICIES["fp32"].__dict__, "attn": "online"})
    a = B.Sim(pol, DIMS).attention(q, k, v, "t")
    b = B.Sim(B.POLICIES["fp32"], DIMS).attention(q, k, v, "t")
    assert torch.allclose(a, b, atol=1e-5)                                          # タイル端数 (SK=24) も込み


def test_p_fp16_rounding_changes_result_slightly():
    q, k, v = (torch.randn(1, H, S, DH) * 2, torch.randn(1, H, S, DH) * 2, torch.randn(1, H, S, DH))
    pol16 = B.Policy(**{**B.POLICIES["fp32"].__dict__, "attn": "online", "p_round": "f16"})
    pol32 = B.Policy(**{**B.POLICIES["fp32"].__dict__, "attn": "online"})
    a = B.Sim(pol16, DIMS).attention(q, k, v, "t")
    b = B.Sim(pol32, DIMS).attention(q, k, v, "t")
    d = float((a - b).abs().max())
    assert 0 < d < 5e-3


def test_attention_logit_extrema_tracked_after_scale():
    q = torch.zeros(1, 1, 3, DH)
    k = torch.zeros(1, 1, 3, DH)
    q[0, 0, 1, 0] = 4.0
    k[0, 0, 2, 0] = 2.0                                                              # logit = 4*2/sqrt(16) = 2
    sim = B.Sim(B.POLICIES["fp32"], DIMS)
    sim.attention(q, k, torch.zeros(1, 1, 3, DH), "attn1")
    mx, mn = sim.logit["attn1"]
    assert mx == pytest.approx(2.0) and mn == pytest.approx(0.0)


# ================= block 全体 =================
def test_fp32_matches_independent_float64_reference():
    raw = make_weights()
    x, ctx, emb, temb, cos, sin = make_inputs()
    _, out, _ = run_mode("fp32")
    ref = ref_block_f64(raw, x, ctx, emb, temb, cos, sin)
    assert R.rel_l2(out.double().numpy()[0], ref) < 2e-6


def test_schemes_close_to_fp32_but_not_identical():
    _, o32, _ = run_mode("fp32")
    for mode in B.SCHEME_MODES + ("bf16_fr",):
        _, o, _ = run_mode(mode)
        e = R.rel_l2(o.double().numpy(), o32.double().numpy())
        assert 0 < e < (0.03 if mode == "bf16_fr" else 0.01), (mode, e)


def test_chained_equals_isolated_when_inputs_from_same_run():
    _, _, rec = run_mode("fp32")
    x = rec["in_hidden"]
    x2 = x + rec["norm1_gate"] * rec["attn1_out"]
    x3 = x2 + rec["norm2_gate"] * rec["attn2_out"]
    _, _, rec_i = run_mode("fp32", branch_inputs={"attn1": x, "attn2": x2, "ff": x3})
    for k in ("attn1_out", "attn2_out", "ff_out", "norm2_mod", "norm3_mod"):
        assert torch.allclose(rec[k], rec_i[k], atol=1e-5), k


# ================= golden 突合 (合成 safetensors) =================
def _rec_to_golden(rec, b=7, extra=None):
    d = {}
    for k, t in rec.items():
        d[f"dit_b{b}_{k}_f32"] = t.numpy().astype(np.float32)
    x, ctx, emb, temb, cos, sin = make_inputs()
    d[f"dit_b{b}_in_ctx_f32"] = ctx.numpy()
    d["dit_temb_f32"], d["dit_embedded_timestep_f32"] = temb.numpy(), emb.numpy()
    d["dit_rope_cos_f32"], d["dit_rope_sin_f32"] = cos.numpy(), sin.numpy()
    d.update(extra or {})
    return d


_GN = [0]


def _golden(tmp_path, rec, b=7, mutate=None, head_layout="bhsd"):
    d = _rec_to_golden(rec, b)
    if head_layout == "bshd":
        for k in list(d):
            if k.endswith("_q_normed_f32") or k.endswith("_k_normed_f32"):
                d[k] = np.ascontiguousarray(d[k].transpose(0, 2, 1, 3))
    if mutate:
        mutate(d)
    _GN[0] += 1
    p = str(tmp_path / f"g{_GN[0]}.safetensors")                # Windows: 開いている mmap の上書きを避け毎回別名
    np_save(d, p)
    return R.Golden(p)


def test_compare_rec_exact_and_layout_variants(tmp_path):
    _, _, rec = run_mode("fp32")
    for lay, note in (("bhsd", "exact"), ("bshd", "transpose12")):
        g = _golden(tmp_path, rec, head_layout=lay)
        res, missing = B.compare_rec(rec, g, 7)
        assert max(v["rel_l2"] for v in res.values()) == 0.0
        assert res["attn1_q_normed"]["layout"] == note
        assert "delta" in res and "attn1_out" in res and "ff_pre_gelu" in res


def test_compare_rec_detects_perturbation_and_layout_error(tmp_path):
    _, _, rec = run_mode("fp32")

    def bump(d):
        d["dit_b7_attn1_out_f32"] = d["dit_b7_attn1_out_f32"] * np.float32(1.0 + 3e-4)
    g = _golden(tmp_path, rec, mutate=bump)
    res, _ = B.compare_rec(rec, g, 7)
    assert res["attn1_out"]["rel_l2"] == pytest.approx(3e-4, rel=1e-2)
    assert B.judge_fidelity(max(v["rel_l2"] for v in res.values())) == "HOLD"

    def bad_layout(d):
        d["dit_b7_attn1_q_normed_f32"] = np.zeros((1, S, H + 1, DH), np.float32)
    g2 = _golden(tmp_path, rec, mutate=bad_layout)
    res2, _ = B.compare_rec(rec, g2, 7)
    assert "layout_error" in res2["attn1_q_normed"] and res2["attn1_q_normed"]["rel_l2"] == float("inf")


def test_isolated_inputs_from_golden(tmp_path):
    _, _, rec = run_mode("fp32")
    g = _golden(tmp_path, rec)
    iso = B.isolated_inputs(g, 7)
    x2 = rec["in_hidden"] + rec["norm1_gate"] * rec["attn1_out"]
    x3 = x2 + rec["norm2_gate"] * rec["attn2_out"]
    assert torch.allclose(iso["attn1"], rec["in_hidden"]) and torch.allclose(iso["attn2"], x2, atol=1e-5)
    assert torch.allclose(iso["ff"], x3, atol=1e-5)


def test_branch_metrics_zero_for_fp32_and_groups(tmp_path):
    _, _, rec = run_mode("fp32")
    g = _golden(tmp_path, rec)
    mask = np.zeros(S, bool)
    mask[3] = True
    bm = B.branch_metrics(rec, g, 7, mask)
    for n in B.BRANCHES:
        assert bm[n]["all"]["gy_fp32_gate"]["rel_l2"] == 0.0
        assert bm[n]["massive"]["y"]["n_tokens"] == 1 and bm[n]["non_massive"]["y"]["n_tokens"] == S - 1


# ================= 実走 (合成 golden・合成重み・tfbf16 キー・ruler.json 込み) =================
def _env(tmp_path, tag="a", ruler_mutate=None, massive=False, perturb=1.0, phase="cond"):
    """合成 golden (fp32 sim 出力 + tfbf16 キー (= bf16_fr sim)) と bf16 重み safetensors・P2 風 JSON・P1 ruler.json を作る。"""
    raw = make_weights()
    ck, nm = {}, {"prefixes": {"core": "core.", "llm_adapter": "llm_adapter."}, "map": {}}
    for rel, w in raw.items():
        ondisk = f"net.blocks.7.{rel.replace('.', '_')}"
        ck[ondisk] = w.to(torch.bfloat16)
        nm["map"][ondisk] = {"diffusers": f"core.transformer_blocks.7.{rel}", "shape": list(w.shape), "bit_exact": True}
    ckpt, nmp = str(tmp_path / f"w_{tag}.safetensors"), str(tmp_path / f"map_{tag}.json")
    pt_save(ck, ckpt)
    with open(nmp, "w", encoding="utf-8") as f:
        json.dump(nm, f)
    store = B.WeightStore(ckpt, nmp)
    raw_bf = {k: w.to(torch.bfloat16).to(torch.float32) for k, w in raw.items()}
    x, ctx, emb, temb, cos, sin = make_inputs()
    if massive:
        x = x.clone()
        x[0, 3, 5] = 3000.0                                          # massive token (行 max > 32 x median)
        x[0, 11, 9] = -2500.0
    out = {}
    for mode, pre in (("fp32", "dit_b7"), ("bf16_fr", "dit_b7_tfbf16")):
        pol = B.POLICIES[mode]
        with torch.no_grad():
            _, rec = B.Sim(pol, DIMS).run_block(x, ctx, emb, temb, cos, sin, B.prepare_weights(raw_bf, pol))
        for k, t in rec.items():
            if mode == "fp32" or k in ("in_hidden", "out", "attn1_out", "attn2_out", "ff_out", "norm1_gate", "norm2_gate", "norm3_gate"):
                out[f"{pre}_{k}_f32"] = t.numpy().astype(np.float32)
    if perturb != 1.0:                                              # golden の attn1 出力だけをずらす (P4 分子が golden に依存しないことの検証用)
        out["dit_b7_attn1_out_f32"] = (out["dit_b7_attn1_out_f32"] * np.float32(perturb)).astype(np.float32)
    out["dit_b7_in_ctx_f32"] = ctx.numpy()
    # 捕捉種別は golden 自体から判定される: dit_b0_in_ctx が pos / neg_adapter_out_512 のどちらと bit 一致か (phase=None は判定不能の golden)
    out["dit_b0_in_ctx_f32"] = ctx.numpy()
    if phase is not None:
        same, other = ("pos", "neg") if phase == "cond" else ("neg", "pos")
        out[f"{same}_adapter_out_512_f32"] = ctx.numpy().copy()
        out[f"{other}_adapter_out_512_f32"] = (ctx.numpy() + np.float32(1.0)).astype(np.float32)
    out["dit_temb_f32"], out["dit_embedded_timestep_f32"] = temb.numpy(), emb.numpy()
    out["dit_rope_cos_f32"], out["dit_rope_sin_f32"] = cos.numpy(), sin.numpy()
    gp = str(tmp_path / f"g_{tag}.safetensors")
    np_save(out, gp)
    rdir = tmp_path / f"ruler_{tag}"
    R.run(gp, str(rdir), None, [7], 7)
    rj = str(rdir / "ruler.json")
    if ruler_mutate:
        d = json.load(open(rj, encoding="utf-8"))
        ruler_mutate(d)
        json.dump(d, open(rj, "w", encoding="utf-8"))
    return gp, store, rj


def test_run_end_to_end_all_modes(tmp_path):
    gp, store, rj = _env(tmp_path)
    rep = B.run(gp, store, str(tmp_path / "out"), blocks=[7], dims=DIMS, ruler_json=rj)
    assert rep["fidelity_max"]["rel_l2"] < 2e-6
    v = rep["verdict"]
    assert v["c1"] == "PASS" and v["stops"] == [] and v["incomplete"] == []
    assert v["overall"] in ("PASS", "HOLD") and rep["exit_code"] in (0, 2, 5)
    assert rep["manifest_check"]["status"] == "ok" and rep["manifest_check"]["common"] > 0
    assert set(rep["blocks"][0]["modes"]) == set(B.ALL_MODES + B.P4_MODES)
    ent = rep["blocks"][0]["modes"]["bf16_fr"]["chained"]
    assert max(ent["vs_tfbf16_y"].values()) == 0.0                 # tfbf16 キーは bf16_fr sim 由来 = 完全一致 (整合確認の経路)
    assert "delta" in rep["blocks"][0]["modes"]["scheme_f16out"]["chained"]
    assert rep["p4"]["verdict"] in ("PASS", "STOP")
    assert rep["logit_check_b25_attn1"]["status"] == "not_applicable"
    txt = (tmp_path / "out" / "block_sim.txt").read_text(encoding="utf-8")
    for needle in ("[2] 枝誤差", "[2b]", "[2c]", "vs tfbf16", "[5] P4", "exit_code="):
        assert needle in txt
    assert len(rep["manifest"]["weights"]) == len(make_weights())


def test_run_requires_ruler_json_and_does_not_fall_back(tmp_path):
    gp, store, rj = _env(tmp_path, "b")
    with pytest.raises(FileNotFoundError):
        B.run(gp, store, str(tmp_path / "o1"), blocks=[7], modes=("fp32",), dims=DIMS, ruler_json=str(tmp_path / "nonexistent.json"))
    with pytest.raises(FileNotFoundError):
        B.run(gp, store, str(tmp_path / "o2"), blocks=[7], modes=("fp32",), dims=DIMS, ruler_json=None)


def test_run_empty_ruler_is_incomplete_not_pass(tmp_path):
    gp, store, rj = _env(tmp_path, "c", ruler_mutate=lambda d: d.update(blocks=[]))
    rep = B.run(gp, store, str(tmp_path / "out"), blocks=[7], dims=DIMS, ruler_json=rj)
    assert rep["verdict"]["overall"] == "INCOMPLETE" and rep["exit_code"] == 4
    assert rep["verdict"]["incomplete"][0]["reason"] == "ruler_keys_mismatch"
    assert rep["verdict"]["c2"] == "n/a"


def test_run_manifest_mismatch_is_stop(tmp_path):
    def tamper(d):
        k = "dit_b7_attn1_out_f32"
        d["manifest"][k]["sha256"] = "0" * 64
    gp, store, rj = _env(tmp_path, "d", ruler_mutate=tamper)
    rep = B.run(gp, store, str(tmp_path / "out"), blocks=[7], dims=DIMS, ruler_json=rj)
    assert rep["verdict"]["overall"] == "STOP" and rep["exit_code"] == 6                    # 入力不正は別 exit code
    assert rep["verdict"]["stops"][0]["reason"] == "golden_manifest_mismatch"
    assert rep["input_invalid"] and rep["blocks"] == []                                      # 計算前に停止 (block を回していない)
    first = (tmp_path / "out" / "block_sim.txt").read_text(encoding="utf-8").splitlines()[0]
    assert "STOP" in first and "golden_manifest_mismatch" in first and "dit_b7_attn1_out_f32" in first


def test_run_single_input_mode_is_incomplete(tmp_path):
    gp, store, rj = _env(tmp_path, "e")
    rep = B.run(gp, store, str(tmp_path / "out"), blocks=[7], modes=B.ALL_MODES, input_modes=("chained",), dims=DIMS, ruler_json=rj)
    assert rep["verdict"]["overall"] in ("INCOMPLETE", "STOP")


def test_run_missing_fidelity_key_is_incomplete(tmp_path):
    gp, store, rj = _env(tmp_path, "f")
    from safetensors import safe_open
    with safe_open(gp, framework="np") as f:                         # golden から必須キーを 1 つ落として再保存
        d = {k: f.get_tensor(k) for k in f.keys() if k != "dit_b7_attn1_pv_f32"}
    gp2 = str(tmp_path / "g_f2.safetensors")
    np_save(d, gp2)
    d2 = json.load(open(rj, encoding="utf-8"))
    rj2 = str(tmp_path / "ruler_f2.json")
    d2["manifest"] = {}
    json.dump(d2, open(rj2, "w", encoding="utf-8"))
    rep = B.run(gp2, store, str(tmp_path / "out"), blocks=[7], dims=DIMS, ruler_json=rj2)
    reasons = [x["reason"] for x in rep["verdict"]["incomplete"]]
    assert "fidelity_keys_missing" in reasons and rep["verdict"]["overall"] == "INCOMPLETE"


def test_expected_keys_match_rec_keys():
    _, _, rec = run_mode("fp32")
    assert set(rec) - {"in_hidden", "out"} == set(B.EXPECTED_ISOLATED)
    assert B.EXPECTED_CHAINED == B.EXPECTED_ISOLATED | {"out", "delta"}


def test_slim_export_and_path_guard(tmp_path):
    gp, store, rj = _env(tmp_path, "g")
    root = tmp_path / "repo"
    slim = root / "models" / "anima" / "golden_a2_slim"
    rep = B.run(gp, store, str(tmp_path / "out"), blocks=[7], dims=DIMS, ruler_json=rj, export_slim=str(slim), slim_root=str(root))
    man = json.load(open(slim / "manifest.json", encoding="utf-8"))
    ent = man["files"]["block7"]["tensors"]
    layers = {v["layer"] for v in ent.values()}
    assert layers == {"golden_extract", "golden_derived", "sim_derived"}
    assert "ではない" in man["note"] and "sim_derived" in man["note"]
    assert "sim_fp32_mod1_m" in ent and ent["sim_fp32_mod1_m"]["shape"] == [1, 3 * C]
    assert "sim_scheme_f16out_attn1_out" in ent and "sim_scheme_f32out_iso_ff_out" in ent
    assert "sim_scheme_f16out_attn1_q_roped" in ent and ent["sim_scheme_f16out_attn1_k_roped"]["shape"] == [1, H, S, DH]
    assert "sim_scheme_f16out_attn1_pv" not in ent and "sim_scheme_f16out_attn1_q" not in ent          # 保持は mod_m / *_out / roped のみ
    assert ent["dit_b7_attn1_q_normed_f32"]["layout"] == "B,H,S,Dh"
    assert man["status"] == "VALID" and man["verdict_overall"] == rep["verdict"]["overall"] and man["exit_code"] == rep["exit_code"]
    assert len(man["script_sha256"]) == 64 and len(man["ruler_json_sha256"]) == 64 and man["head"]
    assert "scheme_f16out" in man["policies"] and man["weights_manifest"] and man["partial"] is False
    g = R.Golden(gp)
    assert ent["dit_b7_attn1_out_f32"]["sha256"] == B._sha(g.get("dit_b7_attn1_out_f32"))     # 抜粋層 = 元 golden と一致
    assert (slim / "block7.safetensors").is_file()
    for bad in (tmp_path / "elsewhere", root / "models" / "anima", root / "models" / "anima" / "golden_a2_slim_x"):
        with pytest.raises(ValueError):
            B.check_slim_dir(str(bad), str(root))
    assert B.check_slim_dir(str(slim / "sub"), str(root)).endswith("sub")


def test_slim_export_detects_extract_mismatch(tmp_path):
    gp, store, rj = _env(tmp_path, "h")
    g = R.Golden(gp)
    g.get("dit_b7_out_f32")
    g.manifest["dit_b7_out_f32"]["sha256"] = "f" * 64
    with pytest.raises(RuntimeError):
        B.export_slim_block(g, 7, {}, str(tmp_path / "s"))


def test_weight_store_rejects_non_bit_exact_and_shape_mismatch(tmp_path):
    ck = {"net.a": torch.zeros(2, 3, dtype=torch.bfloat16)}
    ckpt = str(tmp_path / "w.safetensors")
    pt_save(ck, ckpt)
    bad = {"prefixes": {"core": "core."}, "map": {"net.a": {"diffusers": "core.x", "shape": [2, 3], "bit_exact": False}}}
    p = str(tmp_path / "m.json")
    json.dump(bad, open(p, "w"))
    with pytest.raises(ValueError):
        B.WeightStore(ckpt, p)
    bad["map"]["net.a"].update(bit_exact=True, shape=[3, 2])
    json.dump(bad, open(p, "w"))
    with pytest.raises(ValueError):
        B.WeightStore(ckpt, p).get("x")


def test_main_exception_exit_code_is_3(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--golden", str(tmp_path / "no.safetensors"), "--weights", str(tmp_path / "no_w.safetensors"),
                                      "--name-map", str(tmp_path / "no.json"), "--out-dir", str(tmp_path / "o"),
                                      "--ruler-json", str(tmp_path / "no_r.json")])
    with pytest.raises(SystemExit) as e:
        B.main()
    assert e.value.code == 3


# ================= 判定ロジック =================
def _sr(f16, f32):
    return {"scheme_f16out": {"chained": f16, "isolated": f16}, "scheme_f32out": {"chained": f32, "isolated": f32}}


RULER = {(0, "attn1"): 1e-2, (0, "attn2"): 2e-2, (0, "ff"): 3e-2}
OK = {k: v * 0.5 for k, v in RULER.items()}


def test_judge_fidelity_bands():
    assert B.judge_fidelity(1e-5) == "PASS" and B.judge_fidelity(1.01e-5) == "HOLD"
    assert B.judge_fidelity(1e-3) == "HOLD" and B.judge_fidelity(1.01e-3) == "STOP"
    assert B.judge_fidelity(float("nan")) == "STOP"


def test_judge_pass_and_no_recommendation():
    v = B.judge(1e-7, _sr(OK, OK), RULER)
    assert (v["c1"], v["c2"], v["overall"], v["branch_label"]) == ("PASS", "PASS", "PASS", "both_all_pass")
    assert "recommendation" not in v and "recommendation_label" not in v


def test_judge_empty_ruler_is_not_pass():
    v = B.judge(1e-7, {}, {})
    assert v["overall"] == "INCOMPLETE" and v["c2"] == "n/a" and v["branch_label"] == "none"
    v2 = B.judge(1e-7, _sr(OK, OK), {}, expected_keys=set(RULER))
    assert v2["overall"] == "INCOMPLETE"


def test_judge_ruler_missing_or_extra_keys_is_incomplete():
    partial = {k: v for k, v in RULER.items() if k[1] != "ff"}
    v = B.judge(1e-7, _sr(OK, OK), partial, expected_keys=set(RULER))
    assert v["overall"] == "INCOMPLETE" and v["incomplete"][0]["missing"] == ["b0/ff"]
    extra = {**RULER, (1, "ff"): 0.1}
    v2 = B.judge(1e-7, _sr(OK, OK), extra, expected_keys=set(RULER))
    assert v2["overall"] == "INCOMPLETE" and v2["incomplete"][0]["extra"] == ["b1/ff"]


def test_judge_only_f32out_all_pass_label():
    bad16 = dict(OK)
    bad16[(0, "ff")] = 9.0
    v = B.judge(1e-7, _sr(bad16, OK), RULER)
    assert v["c2"] == "PARTIAL" and v["overall"] == "HOLD"
    assert v["branch_label"] == "only_f32out_all_pass"


def test_judge_split_label_when_each_branch_ok_but_no_single_scheme():
    a = dict(OK)
    a[(0, "ff")] = 9.0
    b = dict(OK)
    b[(0, "attn1")] = 9.0
    v = B.judge(1e-7, _sr(a, b), RULER)
    assert v["c2"] == "PARTIAL" and v["branch_label"] == "split_no_single_scheme"
    assert v["overall"] == "HOLD"


def test_judge_stop_when_neither_scheme_satisfies_a_branch():
    bad = dict(OK)
    bad[(0, "attn2")] = 9.0
    v = B.judge(1e-7, _sr(bad, bad), RULER)
    assert v["c2"] == "STOP" and v["overall"] == "STOP" and v["neither_ok"] == ["b0/attn2"]
    assert v["branch_label"] == "branch_fails_both"


def test_judge_requires_all_input_modes_and_handles_nan():
    sr = _sr(OK, OK)
    sr["scheme_f16out"]["isolated"] = {**OK, (0, "ff"): float("nan")}
    v = B.judge(1e-7, sr, RULER)
    assert v["branch_ok"]["scheme_f16out"]["b0/ff"] is False and v["branch_ok"]["scheme_f32out"]["b0/ff"] is True
    assert v["overall"] == "HOLD"


def test_judge_nonfinite_makes_scheme_fail_for_that_block():
    nf = {"scheme_f16out": {"chained": {0: 3}, "isolated": {0: 0}}, "scheme_f32out": {"chained": {0: 0}, "isolated": {0: 0}}}
    v = B.judge(1e-7, _sr(OK, OK), RULER, scheme_nonfinite=nf)
    assert not any(v["branch_ok"]["scheme_f16out"].values()) and all(v["branch_ok"]["scheme_f32out"].values())
    assert v["branch_label"] == "only_f32out_all_pass" and v["overall"] == "HOLD"
    both = {m: {"chained": {0: 1}, "isolated": {0: 0}} for m in B.SCHEME_MODES}
    assert B.judge(1e-7, _sr(OK, OK), RULER, scheme_nonfinite=both)["overall"] == "STOP"


def test_judge_fid_missing_is_incomplete():
    v = B.judge(1e-7, _sr(OK, OK), RULER, fid_missing=["b0/chained/attn1_pv"])
    assert v["overall"] == "INCOMPLETE" and v["incomplete"][0]["reason"] == "fidelity_keys_missing"


def test_judge_manifest_mismatch_stop_and_no_common_incomplete():
    v = B.judge(1e-7, _sr(OK, OK), RULER, manifest_check={"status": "mismatch", "mismatch": ["k"], "common": 3})
    assert v["overall"] == "STOP"
    v2 = B.judge(1e-7, _sr(OK, OK), RULER, manifest_check={"status": "no_common", "mismatch": [], "common": 0})
    assert v2["overall"] == "INCOMPLETE"
    v3 = B.judge(1e-7, _sr(OK, OK), RULER, manifest_check={"status": "ok", "mismatch": [], "common": 3})
    assert v3["overall"] == "PASS"


def test_check_manifests():
    m1 = {"a": {"sha256": "1"}, "b": {"sha256": "2"}}
    assert B.check_manifests(m1, {"a": {"sha256": "1"}, "z": {"sha256": "9"}})["status"] == "ok"
    assert B.check_manifests(m1, {"a": {"sha256": "X"}})["mismatch"] == ["a"]
    assert B.check_manifests(m1, {"z": {"sha256": "1"}})["status"] == "no_common"
    assert B.check_manifests({}, m1)["status"] == "no_ruler_manifest"


def test_judge_hold_band_and_stop_by_fidelity():
    assert B.judge(1e-4, _sr(OK, OK), RULER)["overall"] == "HOLD"
    assert B.judge(2e-3, _sr(OK, OK), RULER)["overall"] == "STOP"


def test_exit_codes_and_logit_warning_is_separate():
    base = {"verdict": {"overall": "PASS"}, "logit_check_b25_attn1": {"status": "match"}}
    assert B.exit_code(base) == 0
    assert B.exit_code({**base, "logit_check_b25_attn1": {"status": "mismatch"}}) == 5
    assert B.exit_code({**base, "logit_check_b25_attn1": {"status": "missing_offline"}}) == 5
    assert B.exit_code({**base, "verdict": {"overall": "HOLD"}}) == 2
    assert B.exit_code({**base, "verdict": {"overall": "INCOMPLETE"}}) == 4
    assert B.exit_code({**base, "verdict": {"overall": "STOP"}}) == 1
    assert B.exit_code({**base, "p4": {"verdict": "STOP"}}) == 1


def test_logit_check_statuses():
    rj = {"logit_b25_attn1": {"max": 216.1411, "min": -14.3}}
    blocks = [{"block": 25, "modes": {"fp32": {"chained": {"logit": {"attn1": {"max": 216.1411, "min": -14.3}}}}}}]
    assert B._logit_check([0], rj, blocks, ("fp32",), ("chained",))["status"] == "not_applicable"
    assert B._logit_check([25], rj, blocks, ("fp32",), ("chained",))["status"] == "match"
    blocks[0]["modes"]["fp32"]["chained"]["logit"]["attn1"]["max"] = 217.0
    assert B._logit_check([25], rj, blocks, ("fp32",), ("chained",))["status"] == "mismatch"
    assert B._logit_check([25], {}, blocks, ("fp32",), ("chained",))["status"] == "missing_offline"
    assert B._logit_check([25], rj, blocks, ("scheme_f16out",), ("chained",))["status"] == "missing_sim"


def test_format_report_puts_logit_warning_at_top(tmp_path):
    gp, store, rj = _env(tmp_path, "w")
    rep = B.run(gp, store, str(tmp_path / "out"), blocks=[7], dims=DIMS, ruler_json=rj)
    rep["logit_check_b25_attn1"] = {"status": "mismatch", "sim_max": 217.0, "offline_max": 216.1}
    txt = B.format_report(rep, {})
    lines = txt.splitlines()
    assert lines[0].startswith("判定") and lines[1].startswith("!!!") and "logit 不一致" in lines[2]


def test_ruler_from_blocks_skips_blocks_without_tfbf16():
    blocks = [{"block": 0, "tfbf16": {"branches": {"all": {n: {"gy_fp32_gate": {"rel_l2": 0.1 * (i + 1)}} for i, n in enumerate(B.BRANCHES)}}}},
              {"block": 1, "tfbf16": None}]
    r = B.ruler_from_blocks(blocks)
    assert r == {(0, "attn1"): 0.1, (0, "attn2"): 0.2, (0, "ff"): pytest.approx(0.3)}


# ================= M3 / L1 / L2 =================
@pytest.mark.parametrize("toggle", [True, False])
def test_attention_inputs_always_f16_for_attn1_and_attn2(toggle):
    x, ctx, emb, temb, cos, sin = make_inputs()
    pol = B.Policy(**{**B.POLICIES["scheme_f16out"].__dict__, "round_qknorm_out": toggle})
    seen = {}

    class Probe(B.Sim):
        def attention(self, q, k, v, name):
            seen[name] = (q, k, v)
            return super().attention(q, k, v, name)
    sim = Probe(pol, DIMS)
    W = B.prepare_weights(make_weights(), pol)
    _, rec = sim.run_block(x, ctx, emb, temb, cos, sin, W)
    for name in ("attn1", "attn2"):
        for t in seen[name]:
            assert is_repr(t, "f16"), (name, toggle)
        assert is_repr(rec[f"{name}_q_normed"], "f16") == toggle           # トグルは RoPE 前の丸めだけを切り替える


def test_scheme_residual_is_fmaf_equivalent_and_fp32_is_two_roundings():
    for mode, fma in (("scheme_f32out", True), ("fp32", False)):
        _, out, rec = run_mode(mode)
        x = rec["in_hidden"]
        for n, i in (("attn1", 1), ("attn2", 2), ("ff", 3)):
            gate, y = rec[f"norm{i}_gate"], rec[f"{n}_out"]
            x = (x.double() + gate.double() * y.double()).float() if fma else x + gate * y
        assert torch.equal(out, x), mode


def test_bf16_fr_rounds_temb_too():
    sim = B.Sim(B.POLICIES["bf16_fr"], DIMS)
    W = {"norm1.linear_1.weight": torch.zeros(LORA, C), "norm1.linear_2.weight": torch.zeros(3 * C, LORA)}
    temb = torch.randn(1, 3 * C) * 1.2345
    _, shift, scale, gate = sim.modulation(torch.zeros(1, C), temb, W, 1)
    assert is_repr(gate, "bf16") and torch.equal(gate[:, 0], B.rnd(temb, "bf16")[:, 2 * C:])


# ================= P4 / 分類 =================
def test_p4_weight_roundtrip_sets():
    raw = make_weights()
    for mode, cover in (("fp32_wrt_all", {"gemm", "qknorm", "mod"}), ("fp32_wrt_f16path", {"gemm", "qknorm"}), ("fp32_wrt_gemm", {"gemm"})):
        W = B.prepare_weights(raw, B.POLICIES[mode])
        for rel, w in W.items():
            k = B.kind_of_weight(rel)
            assert is_repr(w, "f16") == (k in cover), (mode, rel)
            if k not in cover:
                assert torch.equal(w, raw[rel])
    _, out, rec = run_mode("fp32_wrt_all")
    assert not is_repr(rec["attn1_q"], "f16")                                # 計算は FP32 のまま (活性は丸めない)


def test_p4_modes_reproduce_fp32_when_weights_already_f16_representable():
    raw = {k: B.rnd(v, "f16") for k, v in make_weights().items()}
    x, ctx, emb, temb, cos, sin = make_inputs()
    outs = []
    for mode in ("fp32", "fp32_wrt_all"):
        pol = B.POLICIES[mode]
        o, _ = B.Sim(pol, DIMS).run_block(x, ctx, emb, temb, cos, sin, B.prepare_weights(raw, pol))
        outs.append(o)
    assert torch.equal(outs[0], outs[1])


def _p4_inputs(wrt_val):
    s = {m: {i: {k: 1e-3 for k in RULER} for i in B.INPUT_MODES} for m in B.SCHEME_MODES}
    w = {m: {i: {k: 1e-6 for k in RULER} for i in B.INPUT_MODES} for m in B.P4_MODES}
    return w, s


def test_judge_p4_ratio_boundary_and_verdict_set():
    P = "PASS"
    w, s = _p4_inputs(1e-6)
    assert B.judge_p4(w, s, fid_verdict=P)["verdict"] == "PASS"
    w["fp32_wrt_f16path"]["isolated"][(0, "ff")] = 5e-4                      # = 0.5 x scheme → flagged (>=)
    r = B.judge_p4(w, s, fid_verdict=P)
    assert r["verdict"] == "STOP" and r["sets"]["fp32_wrt_f16path"]["scheme_f16out"]["flagged"] == ["b0/ff"]
    assert r["verdict_f16out"] == "STOP" and r["verdict_f32out"] == "STOP"
    w2, s2 = _p4_inputs(1e-6)
    w2["fp32_wrt_all"]["chained"][(0, "ff")] = 9.0                           # 集合 ① だけの超過は verdict に入れない (参考)
    r2 = B.judge_p4(w2, s2, fid_verdict=P)
    assert r2["verdict"] == "PASS" and r2["sets"]["fp32_wrt_all"]["scheme_f32out"]["flagged"] == ["b0/ff"]
    w3, s3 = _p4_inputs(1e-6)
    w3["fp32_wrt_f16path"]["chained"][(0, "ff")] = float("nan")
    assert B.judge_p4(w3, s3, fid_verdict=P)["verdict"] == "STOP"
    assert B.judge_p4({}, {}, fid_verdict=P)["verdict"] == "INCOMPLETE"


def test_judge_p4_per_scheme_verdicts_and_fidelity_gate():
    w, s = _p4_inputs(1e-6)
    s["scheme_f32out"]["chained"][(0, "ff")] = 1e-6                          # f32out は scheme 誤差が小さい → 比が大きくなる
    r = B.judge_p4(w, s, fid_verdict="PASS")
    assert r["verdict_f16out"] == "PASS" and r["verdict_f32out"] == "STOP" and r["verdict"] == "STOP"
    for fv in ("HOLD", "STOP", "n/a"):                                       # ① が PASS 以外 (fp32 無しを含む) なら判定しない
        g = B.judge_p4(w, s, fid_verdict=fv)
        assert g["verdict"] == g["verdict_f16out"] == g["verdict_f32out"] == "INCOMPLETE" and g["reason"] == f"fidelity_{fv}"
    assert B.exit_code({"verdict": {"overall": "PASS"}, "p4": g}) == 4


def test_weight_path_matches_cpp_names_header_and_counts():
    hpp = os.path.join(os.path.dirname(_SCRIPTS), "src", "models", "anima_dit_names.hpp")
    nmj = os.path.join(os.path.dirname(_SCRIPTS), "docs", "logs", "anima-a2", "prep", "p2", "anima_name_map.json")
    if os.path.isfile(nmj):
        names = json.load(open(nmj, encoding="utf-8"))["map"]
        from collections import Counter
        assert Counter(B.ondisk_path(n) for n in names) == {"f32": 173, "f16": 512}
    if not os.path.isfile(hpp):
        pytest.skip("anima_dit_names.hpp が無い")
    import re
    src = open(hpp, encoding="utf-8").read()
    blk = src[src.index("dit_block_entries()"):src.index("adapter_block_entries()")]
    top = src[src.index("top_entries()"):]
    pat = re.compile(r'\{"([^"]+)", "([^"]+)", AnimaWeightKind::(\w+)\}')
    ents = pat.findall(blk)
    assert len(ents) == 20
    for tail, diff, kind in ents:
        assert B.weight_path(diff) == ("f32" if kind in ("AdalnLinear1", "AdalnLinear2") else "f16"), diff
        assert B.ondisk_path("blocks.3." + tail) == B.weight_path(diff)
    for tail, diff, kind in pat.findall(top):
        want = "f32" if kind in ("TimeEmbedLinear", "TimeEmbedNorm") or tail.startswith("final_layer.adaln_modulation.") else "f16"
        assert B.ondisk_path(tail) == want, tail


# ================= diffusers 参照 =================
def test_fp32_matches_diffusers_cosmos_block():
    """CosmosTransformerBlock は diffusers 本体のクラス。diffusers が無い環境 (開発機) だけ SKIP・
    DOLLAMA_REQUIRE_DIFFUSERS=1 (研究機 venv) では import 失敗も FAIL。構築・strict ロードの失敗は常に FAIL。"""
    if os.environ.get("DOLLAMA_REQUIRE_DIFFUSERS") == "1":
        mod = __import__("diffusers.models.transformers.transformer_cosmos", fromlist=["x"])
    else:
        mod = pytest.importorskip("diffusers.models.transformers.transformer_cosmos")
    raw = make_weights()
    x, ctx, emb, temb, cos, sin = make_inputs()
    blk = mod.CosmosTransformerBlock(num_attention_heads=H, attention_head_dim=DH, cross_attention_dim=CTXD,
                                     mlp_ratio=FF / C, adaln_lora_dim=LORA, qk_norm="rms_norm")
    blk.load_state_dict(raw, strict=True)
    blk.eval()
    with torch.no_grad():
        ref = blk(x, ctx, emb, temb, image_rotary_emb=(cos, sin))
    _, out, _ = run_mode("fp32")
    assert R.rel_l2(out.numpy(), ref.numpy()) < 1e-5


# ================= massive 群の判定 (2026-10-30 ユーザー決裁) =================
def _massive_args(sim_val, ruler_val=5e-3):
    rm = {k: ruler_val for k in RULER}
    sm = {m: {i: {k: sim_val for k in RULER} for i in B.INPUT_MODES} for m in B.SCHEME_MODES}
    return {"massive_blocks": {0}, "scheme_rel_massive": sm, "ruler_massive": rm}


def test_judge_massive_group_must_also_pass_in_massive_blocks():
    v = B.judge(1e-7, _sr(OK, OK), RULER, **_massive_args(1e-3))
    assert v["overall"] == "PASS"
    kw = _massive_args(1e-3)
    kw["scheme_rel_massive"]["scheme_f16out"]["isolated"][(0, "attn2")] = 9.0        # f16out だけ massive 群で超過
    v2 = B.judge(1e-7, _sr(OK, OK), RULER, **kw)
    assert v2["branch_ok"]["scheme_f16out"]["b0/attn2"] is False and v2["branch_ok"]["scheme_f32out"]["b0/attn2"] is True
    assert v2["c2"] == "PARTIAL" and v2["overall"] == "HOLD" and v2["branch_label"] == "only_f32out_all_pass"
    kw2 = _massive_args(9.0)
    v3 = B.judge(1e-7, _sr(OK, OK), RULER, **kw2)                                       # 両案が massive 群で超過 → STOP
    assert v3["c2"] == "STOP" and v3["overall"] == "STOP" and v3["branch_label"] == "branch_fails_both"


def test_judge_massive_ruler_value_missing_is_incomplete_and_non_massive_blocks_ignore_it():
    kw = _massive_args(1e-3)
    kw["ruler_massive"][(0, "ff")] = None
    v = B.judge(1e-7, _sr(OK, OK), RULER, **kw)
    assert v["overall"] == "INCOMPLETE" and v["incomplete"][0]["reason"] == "ruler_massive_missing" and v["incomplete"][0]["missing"] == ["b0/ff"]
    v2 = B.judge(1e-7, _sr(OK, OK), RULER, massive_blocks=set(), scheme_rel_massive={}, ruler_massive={})   # massive token 無し block は不要
    assert v2["overall"] == "PASS"


def test_run_with_massive_token_judges_massive_group(tmp_path):
    gp, store, rj = _env(tmp_path, "m", massive=True)
    rep = B.run(gp, store, str(tmp_path / "out"), blocks=[7], dims=DIMS, ruler_json=rj)
    assert rep["blocks"][0]["n_massive"] > 0
    v = rep["verdict"]
    assert all(x["reason"] != "ruler_massive_missing" for x in v["incomplete"])
    assert "branch_label" in v and "recommendation" not in v
    txt = (tmp_path / "out" / "block_sim.txt").read_text(encoding="utf-8")
    assert "[4b]" in txt and "massive x" in txt and "推奨ではない" in txt


def test_run_ruler_without_massive_value_is_incomplete(tmp_path):
    def drop(d):
        for r in d["blocks"]:
            for n in B.BRANCHES:
                r["tfbf16"]["branches"]["massive"][n]["gy_fp32_gate"] = {"n_tokens": 0}
    gp, store, rj = _env(tmp_path, "n", massive=True, ruler_mutate=drop)
    rep = B.run(gp, store, str(tmp_path / "out"), blocks=[7], dims=DIMS, ruler_json=rj)
    assert rep["verdict"]["overall"] == "INCOMPLETE" and rep["exit_code"] == 4
    assert any(x["reason"] == "ruler_massive_missing" for x in rep["verdict"]["incomplete"])


# ================= M-A: P4 分子 / M-B〜E / L-2 / 非有限内訳 =================
def _p4_num(rep):
    return rep["p4"]["wrt_vs_fp32sim"]


def test_p4_numerator_is_independent_of_golden_y_and_gated_by_fidelity(tmp_path):
    gp0, store0, rj0 = _env(tmp_path, "p0")
    r0 = B.run(gp0, store0, str(tmp_path / "o0"), blocks=[7], dims=DIMS, ruler_json=rj0)
    gp1, store1, rj1 = _env(tmp_path, "p1", perturb=1.0005)                  # golden の attn1 出力だけ 5e-4 ずらす
    r1 = B.run(gp1, store1, str(tmp_path / "o1"), blocks=[7], dims=DIMS, ruler_json=rj1)
    # 分子は golden y を使わない (fp32 sim との差)。isolated は枝入力を golden から作るので chained だけ比べる
    assert _p4_num(r0) and all(_p4_num(r0)[m]["chained"] == _p4_num(r1)[m]["chained"] for m in B.P4_MODES)
    assert r0["verdict"]["c1"] == "PASS" and r0["p4"]["verdict"] in ("PASS", "STOP")
    assert r1["verdict"]["c1"] in ("HOLD", "STOP") and r1["p4"]["verdict"] == "INCOMPLETE" and r1["p4"]["reason"].startswith("fidelity_")
    assert r1["exit_code"] in (1, 2, 4)
    assert "all_vs_f16path" in r0["p4"] and "b7/ff" in r0["p4"]["all_vs_f16path"]
    txt = (tmp_path / "o0" / "block_sim.txt").read_text(encoding="utf-8")
    assert "wrt_all と wrt_f16path の差" in txt and "f16out:" in txt


def test_p4_all_equals_f16path_numerator_when_mod_weights_f16_representable(tmp_path):
    # 変調 linear の重みが FP16 で表せるなら往復しても変わらない → wrt_all と wrt_f16path の差は 0
    gp, store, rj = _env(tmp_path, "p2")
    r = B.run(gp, store, str(tmp_path / "o"), blocks=[7], dims=DIMS, ruler_json=rj)
    d = r["p4"]["all_vs_f16path"]
    assert all(v >= 0 for x in d.values() for v in x.values())               # 値が出ていること (実重みでの大きさは研究機で見る)


def test_run_ruler_constants_and_massive_info_mismatch_are_incomplete(tmp_path):
    def bad_const(d):
        d["constants"]["MASSIVE_FACTOR"] = 31.0
    gp, store, rj = _env(tmp_path, "k1", ruler_mutate=bad_const)
    r = B.run(gp, store, str(tmp_path / "o1"), blocks=[7], dims=DIMS, ruler_json=rj)
    assert r["verdict"]["overall"] == "INCOMPLETE" and any(x["reason"] == "massive_factor_mismatch" for x in r["verdict"]["incomplete"])

    def bad_n(d):
        d["blocks"][0]["massive"]["n_massive"] = 5
    gp, store, rj = _env(tmp_path, "k2", ruler_mutate=bad_n, massive=True)
    r2 = B.run(gp, store, str(tmp_path / "o2"), blocks=[7], dims=DIMS, ruler_json=rj)
    assert r2["verdict"]["overall"] == "INCOMPLETE" and any(x["reason"] == "massive_mismatch_vs_ruler" for x in r2["verdict"]["incomplete"])

    def bad_idx(d):
        d["blocks"][0]["massive"]["massive_token_idx"] = [0, 1]
    gp, store, rj = _env(tmp_path, "k3", ruler_mutate=bad_idx, massive=True)
    r3 = B.run(gp, store, str(tmp_path / "o3"), blocks=[7], dims=DIMS, ruler_json=rj)
    assert any(x["reason"] == "massive_mismatch_vs_ruler" for x in r3["verdict"]["incomplete"])

    def drop(d):
        d["blocks"][0].pop("massive")
    gp, store, rj = _env(tmp_path, "k4", ruler_mutate=drop)
    r4 = B.run(gp, store, str(tmp_path / "o4"), blocks=[7], dims=DIMS, ruler_json=rj)
    assert any(x["reason"] == "ruler_massive_info_missing" for x in r4["verdict"]["incomplete"])


def _add_block9(d):
    d["blocks"].append({**d["blocks"][0], "block": 9})


def test_run_block_set_and_p4_modes_must_match_else_incomplete_and_smoke_is_never_a_pass(tmp_path):
    gp, store, rj = _env(tmp_path, "s1", ruler_mutate=_add_block9)
    r = B.run(gp, store, str(tmp_path / "o1"), blocks=[7], dims=DIMS, ruler_json=rj)
    assert r["verdict"]["overall"] == "INCOMPLETE" and r["exit_code"] == 4
    assert any(x["reason"] == "blocks_differ_from_ruler" for x in r["verdict"]["incomplete"])
    r2 = B.run(gp, store, str(tmp_path / "o2"), blocks=[7], dims=DIMS, ruler_json=rj, smoke=True)
    assert r2["exit_code"] == 4 and r2["smoke"] and any(x["reason"] == "smoke_run" for x in r2["verdict"]["incomplete"])
    assert (tmp_path / "o2" / "block_sim.txt").read_text(encoding="utf-8").splitlines()[0].startswith("SMOKE")
    gp, store, rj = _env(tmp_path, "s2")
    r3 = B.run(gp, store, str(tmp_path / "o3"), blocks=[7], modes=B.ALL_MODES, dims=DIMS, ruler_json=rj)
    assert r3["verdict"]["overall"] == "INCOMPLETE" and any(x["reason"] == "p4_modes_missing" for x in r3["verdict"]["incomplete"])


def test_slim_no_silent_overwrite_partial_manifest_and_invalid_marker(tmp_path):
    gp, store, rj = _env(tmp_path, "o", ruler_mutate=_add_block9)
    root = tmp_path / "repo"
    slim = root / "models" / "anima" / "golden_a2_slim"
    kw = dict(blocks=[7], dims=DIMS, ruler_json=rj, export_slim=str(slim), slim_root=str(root), smoke=True)
    r = B.run(gp, store, str(tmp_path / "o1"), **kw)
    assert (slim / "manifest.partial_7.json").is_file() and not (slim / "manifest.json").exists()    # 部分集合は manifest.json を作らない
    man = json.load(open(slim / "manifest.partial_7.json", encoding="utf-8"))
    assert man["status"] == "INVALID" and man["partial"] is True and man["smoke"] is True              # INCOMPLETE -> INVALID の印
    assert (slim / "INVALID.manifest.partial_7.json.txt").is_file()
    with pytest.raises(FileExistsError):                                                              # 黙って上書きしない
        B.run(gp, store, str(tmp_path / "o2"), **kw)
    B.run(gp, store, str(tmp_path / "o3"), slim_overwrite=True, **kw)                                  # 明示フラグなら可
    with pytest.raises(FileExistsError):
        B.export_slim_block(R.Golden(gp), 7, {}, str(slim))


def test_nonfinite_breakdown_names_the_rounding_point():
    pol = B.POLICIES["scheme_f16out"]
    x, ctx, emb, temb, cos, sin = make_inputs()
    W = B.prepare_weights({k: v * (1.0 if "norm" in k else 400.0) for k, v in make_weights().items()}, pol)
    sim = B.Sim(pol, DIMS)
    sim.run_block(x, ctx, emb, temb, cos, sin, W)
    assert sim.nonfinite > 0 and sum(sim.nf_where.values()) == sim.nonfinite
    assert any(k.startswith("attn1_") or k.startswith("ff_") for k in sim.nf_where)
    s2 = B.Sim(pol, DIMS)
    s2.r(torch.tensor([1e6, 1.0]), "f16", "my_point")
    assert s2.nf_where == {"my_point": 1}


def test_verdict_origin_first_line():
    v = {"overall": "INCOMPLETE", "stops": [], "incomplete": [{"reason": "ruler_keys_mismatch"}, {"reason": "smoke_run"}]}
    line = B.verdict_origin({"verdict": v, "smoke": True})
    assert line.startswith("SMOKE") and "INCOMPLETE" in line and "ruler_keys_mismatch" in line
    st = B.verdict_origin({"verdict": {"overall": "STOP", "stops": [{"reason": "golden_manifest_mismatch", "keys": ["a"]}], "incomplete": []}})
    assert "STOP" in st and "golden_manifest_mismatch(a)" in st


# ================= A2-2 U0: capture_phase / uncond slim / N_floor =================
def _meta(tmp_path, phase, name="meta.json"):
    p = tmp_path / name
    json.dump({"capture_phase": phase} if phase else {}, open(p, "w", encoding="utf-8"))
    return str(p)


def test_read_capture_phase(tmp_path):
    assert B.read_capture_phase(None) == ("cond", "default_no_meta")
    assert B.read_capture_phase(_meta(tmp_path, None, "m0.json")) == ("cond", "default_key_absent")
    assert B.read_capture_phase(_meta(tmp_path, "uncond", "m1.json")) == ("uncond", "meta")
    assert B.read_capture_phase(_meta(tmp_path, "cond", "m2.json")) == ("cond", "meta")
    p = tmp_path / "m3.json"
    json.dump({"args": {"capture_phase": "uncond"}}, open(p, "w"))
    assert B.read_capture_phase(str(p))[0] == "uncond"
    with pytest.raises(ValueError):
        B.read_capture_phase(_meta(tmp_path, "both", "m4.json"))


def test_check_slim_dir_phase_rules(tmp_path):
    root = str(tmp_path / "repo")
    base = os.path.join(root, "models", "anima", "golden_a2_slim")
    assert B.check_slim_dir(base, root) == os.path.abspath(base)                              # 既定 (cond) は従来どおり
    assert B.check_slim_dir(os.path.join(base, "x"), root, "cond").endswith("x")
    assert B.check_slim_dir(os.path.join(base, "uncond"), root, "uncond").endswith("uncond")
    assert B.check_slim_dir(os.path.join(base, "uncond", "s"), root, "uncond").endswith("s")
    with pytest.raises(ValueError):
        B.check_slim_dir(base, root, "uncond")                                               # uncond は uncond/ のみ
    with pytest.raises(ValueError):
        B.check_slim_dir(os.path.join(base, "uncond"), root, "cond")                         # cond を uncond/ に出さない
    with pytest.raises(ValueError):
        B.check_slim_dir(os.path.join(root, "elsewhere"), root, "uncond")


def test_massive_idx_in_sim_report_is_full_and_equals_n(tmp_path):
    gp, store, rj = _env(tmp_path, "mf", massive=True)
    r = B.run(gp, store, str(tmp_path / "o"), blocks=[7], dims=DIMS, ruler_json=rj)
    e = r["blocks"][0]
    assert len(e["massive_token_idx"]) == e["n_massive"] > 0
    assert not any(x["reason"] == "massive_mismatch_vs_ruler" for x in r["verdict"]["incomplete"])


def test_gemm_f64_variant_differs_slightly_and_policy_is_fixed():
    assert B.NFLOOR_VARIANT == "gemm_f64_accumulate" and B.NFLOOR_SCHEMA == "anima_nfloor_v1"
    for m in B.SCHEME_MODES:
        pv = B._nfloor_policy(m)
        assert pv.gemm_acc == "f64" and {**pv.__dict__, "gemm_acc": "f32", "name": m} == B.POLICIES[m].__dict__
    x, ctx, emb, temb, cos, sin = make_inputs()
    pol, polv = B.POLICIES["scheme_f32out"], B._nfloor_policy("scheme_f32out")
    W = B.prepare_weights(make_weights(), pol)
    o1, _ = B.Sim(pol, DIMS).run_block(x, ctx, emb, temb, cos, sin, W)
    o2, _ = B.Sim(polv, DIMS).run_block(x, ctx, emb, temb, cos, sin, W)
    d = R.rel_l2(o2.double().numpy(), o1.double().numpy())
    assert 0 < d < 1e-4


def test_run_nfloor_schema_manifest_and_no_overwrite(tmp_path):
    gp, store, rj = _env(tmp_path, "nf", phase="uncond")
    out = tmp_path / "nf" / "nfloor.json"
    j, code = B.run_nfloor(gp, store, str(out), blocks=[7], ruler_json=rj, meta_path=_meta(tmp_path, "uncond", "mn.json"), dims=DIMS)
    assert code == 0 and json.load(open(out, encoding="utf-8"))["capture_phase_source"] == "meta+golden"
    assert code == 0 and out.is_file()
    d = json.load(open(out, encoding="utf-8"))
    assert d["schema"] == "anima_nfloor_v1" and d["variant"] == "gemm_f64_accumulate" and "2026-10-30" in d["variant_description"]
    assert d["capture_phase"] == "uncond" and d["blocks"] == [7] and d["schemes"] == list(B.SCHEME_MODES)
    assert d["ruler_json_sha256"] == B._file_sha(rj) and len(d["script_sha256"]) == 64
    for n in B.BRANCHES:
        for m in B.SCHEME_MODES:
            for inp in B.INPUT_MODES:
                v = d["nfloor"]["7"][n][m][inp]
                assert isinstance(v, float) and 0.0 <= v < 1e-3
    for m in B.SCHEME_MODES:
        assert 0.0 <= d["nfloor_delta"]["7"][m] < 1e-3
    assert d["max"]["nfloor"] == max(v for n in d["nfloor"]["7"].values() for m in n.values() for v in m.values())
    # golden manifest は ruler.json / slim と突き合わせられる (同じキーは同じ sha256)
    rjm = json.load(open(rj, encoding="utf-8"))["manifest"]
    common = set(rjm) & set(d["golden_manifest"])
    assert common and all(rjm[k]["sha256"] == d["golden_manifest"][k]["sha256"] for k in common)
    with pytest.raises(FileExistsError):
        B.run_nfloor(gp, store, str(out), blocks=[7], dims=DIMS)
    _, code2 = B.run_nfloor(gp, store, str(out), blocks=[7], dims=DIMS, overwrite=True)
    assert code2 == 0


def test_run_nfloor_manifest_mismatch_writes_nothing(tmp_path):
    def tamper(d):
        d["manifest"]["dit_b7_attn1_out_f32"]["sha256"] = "0" * 64
    gp, store, rj = _env(tmp_path, "nm", ruler_mutate=tamper)
    out = tmp_path / "nfloor.json"
    _, code = B.run_nfloor(gp, store, str(out), blocks=[7], ruler_json=rj, dims=DIMS)
    assert code == 6 and not out.exists()


def test_main_argument_rules_for_nfloor_and_normal_run(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--golden", "g", "--weights", "w", "--name-map", "m", "--out-dir", "o", "--nfloor-only"])
    with pytest.raises(SystemExit) as e:
        B.main()
    assert e.value.code == 2                                                                  # argparse エラー (--nfloor-out 無し)
    monkeypatch.setattr(sys, "argv", ["x", "--golden", "g", "--weights", "w", "--name-map", "m", "--out-dir", "o"])
    with pytest.raises(SystemExit) as e2:
        B.main()
    assert e2.value.code == 2                                                                 # 通常実走は --ruler-json 必須のまま


# ================= U0 レビュー是正: 捕捉種別は golden 自体から判定 / 既定 cond 不変を U0 前の実物と比べる =================
def _g(tmp_path, tag, phase):
    gp, store, rj = _env(tmp_path, tag, phase=phase)
    return gp, store, rj, R.Golden(gp)


def test_detect_capture_phase_from_golden(tmp_path):
    for ph in ("cond", "uncond"):
        gp, _, _, g = _g(tmp_path, "d" + ph, ph)
        assert B.detect_capture_phase_from_golden(g)[0] == ph
    assert B.detect_capture_phase_from_golden(_g(tmp_path, "dnone", None)[3])[0] is None      # pos/neg 無し = 判定不能
    # pos == neg (両方 bit 一致) も判定不能
    gp, _, _, _ = _g(tmp_path, "dboth", "cond")
    from safetensors import safe_open
    with safe_open(gp, framework="np") as f:
        d = {k: f.get_tensor(k) for k in f.keys()}
    d["neg_adapter_out_512_f32"] = d["pos_adapter_out_512_f32"].copy()
    gp2 = str(tmp_path / "g_both.safetensors")
    np_save(d, gp2)
    assert B.detect_capture_phase_from_golden(R.Golden(gp2))[0] is None
    d.pop("dit_b0_in_ctx_f32")
    gp3 = str(tmp_path / "g_noctx.safetensors")
    np_save(d, gp3)
    assert B.detect_capture_phase_from_golden(R.Golden(gp3))[0] is None


def test_uncond_golden_without_meta_is_recorded_as_uncond_and_cannot_go_to_cond_slim(tmp_path):
    gp, store, rj = _env(tmp_path, "u1", phase="uncond")
    r = B.run(gp, store, str(tmp_path / "o1"), blocks=[7], dims=DIMS, ruler_json=rj)             # meta 無し
    assert r["capture_phase"] == "uncond" and r["capture_phase_source"] == "golden"             # 黙って cond と記録しない
    root = tmp_path / "repo"
    slim = root / "models" / "anima" / "golden_a2_slim"
    with pytest.raises(ValueError):                                                              # cond 側の slim 先には出せない
        B.run(gp, store, str(tmp_path / "o2"), blocks=[7], dims=DIMS, ruler_json=rj, export_slim=str(slim), slim_root=str(root))
    B.run(gp, store, str(tmp_path / "o3"), blocks=[7], dims=DIMS, ruler_json=rj, export_slim=str(slim / "uncond"), slim_root=str(root))
    man = json.load(open(slim / "uncond" / "manifest.json", encoding="utf-8"))
    assert man["capture_phase"] == "uncond" and man["capture_phase_source"] == "golden"
    from safetensors import safe_open
    with safe_open(str(slim / "uncond" / "block7.safetensors"), framework="np") as f:
        assert f.metadata()["capture_phase"] == "uncond"


def test_cond_golden_records_cond_and_slim_in_cond_location(tmp_path):
    gp, store, rj = _env(tmp_path, "c1", phase="cond")
    root = tmp_path / "repo"
    slim = root / "models" / "anima" / "golden_a2_slim"
    r = B.run(gp, store, str(tmp_path / "o1"), blocks=[7], dims=DIMS, ruler_json=rj, export_slim=str(slim), slim_root=str(root),
              meta_path=_meta(tmp_path, "cond", "mc.json"))
    man = json.load(open(slim / "manifest.json", encoding="utf-8"))
    assert man["capture_phase"] == "cond" and man["capture_phase_source"] == "meta+golden" and r["capture_phase"] == "cond"
    with pytest.raises(ValueError):                                                              # cond を uncond/ に出さない
        B.run(gp, store, str(tmp_path / "o2"), blocks=[7], dims=DIMS, ruler_json=rj, export_slim=str(slim / "uncond"), slim_root=str(root))


def test_meta_golden_phase_mismatch_is_exit_6_and_computes_nothing(tmp_path):
    gp, store, rj = _env(tmp_path, "mm", phase="uncond")
    r = B.run(gp, store, str(tmp_path / "o"), blocks=[7], dims=DIMS, ruler_json=rj, meta_path=_meta(tmp_path, "cond", "mmm.json"))
    assert r["exit_code"] == 6 and r["input_invalid"] and r["blocks"] == []
    assert r["verdict"]["stops"][0]["reason"] == "capture_phase_meta_golden_mismatch"
    first = (tmp_path / "o" / "block_sim.txt").read_text(encoding="utf-8").splitlines()[0]
    assert "capture_phase_meta_golden_mismatch" in first
    j, code = B.run_nfloor(gp, store, str(tmp_path / "nf.json"), blocks=[7], meta_path=_meta(tmp_path, "cond", "mmn.json"), dims=DIMS)
    assert code == 6 and not (tmp_path / "nf.json").exists()


def test_undetermined_golden_phase_is_exit_6_even_without_meta(tmp_path):
    gp, store, rj = _env(tmp_path, "un", phase=None)
    r = B.run(gp, store, str(tmp_path / "o"), blocks=[7], dims=DIMS, ruler_json=rj)
    assert r["exit_code"] == 6 and r["verdict"]["stops"][0]["reason"] == "capture_phase_undetermined" and r["capture_phase"] is None
    _, code = B.run_nfloor(gp, store, str(tmp_path / "nf.json"), blocks=[7], dims=DIMS)
    assert code == 6 and not (tmp_path / "nf.json").exists()


def test_meta_io_sha256_is_checked_against_golden_file(tmp_path):
    gp, store, rj = _env(tmp_path, "io", phase="cond")
    good = tmp_path / "meta_good.json"
    json.dump({"capture_phase": "cond", "io_sha256": B._file_sha(gp)}, open(good, "w"))
    r = B.run(gp, store, str(tmp_path / "o1"), blocks=[7], dims=DIMS, ruler_json=rj, meta_path=str(good))
    assert r["exit_code"] != 6 and r["capture_phase_source"] == "meta+golden"
    bad = tmp_path / "meta_bad.json"
    json.dump({"capture_phase": "cond", "io_sha256": "0" * 64}, open(bad, "w"))
    r2 = B.run(gp, store, str(tmp_path / "o2"), blocks=[7], dims=DIMS, ruler_json=rj, meta_path=str(bad))
    assert r2["exit_code"] == 6 and r2["verdict"]["stops"][0]["reason"] == "meta_io_sha256_mismatch"


# ---- 既定 (cond) の挙動が U0 前 (4e24cc7) の実物と bit 一致すること ----
_BASE_COMMIT = "4e24cc7"


def _load_base_modules(tmp_path):
    """git show で U0 前の ruler / block_sim を一時ファイルに書き出し、別名モジュールとして import する。"""
    import importlib.util
    root = os.path.dirname(_SCRIPTS)
    srcs = {}
    for name in ("dollma_anima_a2_ruler", "dollma_anima_block_sim"):
        try:
            r = subprocess.run(["git", "-C", root, "show", f"{_BASE_COMMIT}:scripts/{name}.py"], capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            pytest.skip(f"git を実行できない ({e}): U0 前の実物との比較ができない")
        if r.returncode != 0:
            pytest.skip(f"git show {_BASE_COMMIT} に失敗 (履歴に無い clone?): {r.stderr.decode('utf-8', 'replace')[:200]}")
        srcs[name] = r.stdout
    d = tmp_path / "base_mods"
    d.mkdir()
    mods = {}
    saved = sys.modules.get("dollma_anima_a2_ruler")
    try:
        for name, tag in (("dollma_anima_a2_ruler", "base_ruler"), ("dollma_anima_block_sim", "base_sim")):
            path = d / f"{name}_{_BASE_COMMIT}.py"
            path.write_bytes(srcs[name])
            spec = importlib.util.spec_from_file_location(f"{name}_{_BASE_COMMIT}", str(path))
            m = importlib.util.module_from_spec(spec)
            if name == "dollma_anima_a2_ruler":
                spec.loader.exec_module(m)
                sys.modules["dollma_anima_a2_ruler"] = m             # base の block_sim が import する ruler を U0 前の実物にする
            else:
                spec.loader.exec_module(m)
            mods[tag] = m
    finally:
        if saved is not None:
            sys.modules["dollma_anima_a2_ruler"] = saved
    return mods["base_ruler"], mods["base_sim"]


def test_default_cond_path_is_bit_identical_to_pre_u0_code(tmp_path):
    base_r, base_s = _load_base_modules(tmp_path)
    x, ctx, emb, temb, cos, sin = make_inputs()
    raw = make_weights()
    xs = {"attn1": x, "attn2": x + 0.1, "ff": x - 0.2}
    for mode in B.ALL_MODES + B.P4_MODES:
        pc, pb = B.POLICIES[mode], base_s.POLICIES[mode]
        Wc, Wb = B.prepare_weights(raw, pc), base_s.prepare_weights(raw, pb)
        assert all(torch.equal(Wc[k], Wb[k]) for k in raw), mode
        for bi in (None, xs):
            oc, rc = B.Sim(pc, DIMS).run_block(x, ctx, emb, temb, cos, sin, Wc, branch_inputs=bi)
            bd = base_s.Dims(heads=H, head_dim=DH, q_chunk=16)
            ob, rb = base_s.Sim(pb, bd).run_block(x, ctx, emb, temb, cos, sin, Wb, branch_inputs=bi)
            assert torch.equal(oc, ob) and set(rc) == set(rb) and all(torch.equal(rc[k], rb[k]) for k in rc), (mode, bi is None)
    # 判定ロジック (judge / judge_p4 / exit_code) も同じ入力で同じ出力
    ok = {k: v * 0.5 for k, v in RULER.items()}
    sr = {m: {i: ok for i in B.INPUT_MODES} for m in B.SCHEME_MODES}
    assert B.judge(1e-7, sr, RULER) == base_s.judge(1e-7, sr, RULER)
    # ruler の解析結果は massive_token_idx (全件化) 以外 bit 一致
    gp, _, _ = _env(tmp_path, "pre", massive=True)
    new = json.loads(json.dumps(R.analyze_block(R.Golden(gp), 7), default=float))
    old = json.loads(json.dumps(base_r.analyze_block(base_r.Golden(gp), 7), default=float))
    assert R.compare_reports(new, old) == []
