# -*- coding: utf-8 -*-
"""dollma_dump_anima_golden.py の A0' 拡張 (capture-blocks / extra-hooks / logit probe / dtype) のテスト。

重み・GPU・diffusers 非依存 (小さな偽 block に hook を掛けて検証する)。
実行 (torch 依存のため 3.12):
  py -3.12 -m pytest scripts/tests/test_dollma_dump_anima_golden_a0p.py -q
"""
import os
import sys

import pytest
import torch
import torch.nn.functional as F
from torch import nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import dollma_dump_anima_golden as g

# 従来 (A0) の block0 捕捉キーと順序。既定引数 (capture_blocks=[0]・extra なし) はこれと一致しなければならない
OLD_B0_KEYS = [
    "dit_b0_in_hidden", "dit_b0_in_ctx", "dit_b0_norm1_mod", "dit_b0_norm1_gate", "dit_b0_attn1_out",
    "dit_b0_norm2_mod", "dit_b0_norm2_gate", "dit_b0_attn2_out", "dit_b0_norm3_mod", "dit_b0_norm3_gate",
    "dit_b0_ff_out", "dit_b0_out",
]


class _FakeNorm(nn.Module):
    def __init__(self, c, r):
        super().__init__()
        self.linear_1 = nn.Linear(c, r, bias=False)

    def forward(self, x):
        return x * 1.5, self.linear_1(x).sum(-1, keepdim=True)


class _FakeAttn(nn.Module):
    def __init__(self, c, heads=2):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(c, c, bias=False)
        self.to_k = nn.Linear(c, c, bias=False)
        self.to_v = nn.Linear(c, c, bias=False)
        self.norm_q = nn.LayerNorm(c // heads)
        self.norm_k = nn.LayerNorm(c // heads)
        self.to_out = nn.ModuleList([nn.Linear(c, c, bias=False), nn.Identity()])

    def forward(self, x, ctx=None):
        ctx = x if ctx is None else ctx
        q = self.norm_q(self.to_q(x).unflatten(2, (self.heads, -1)).transpose(1, 2))
        k = self.norm_k(self.to_k(ctx).unflatten(2, (self.heads, -1)).transpose(1, 2))
        v = self.to_v(ctx).unflatten(2, (self.heads, -1)).transpose(1, 2)
        # diffusers native backend と同じくキーワード引数で呼ぶ
        y = F.scaled_dot_product_attention(query=q, key=k, value=v)
        y = y.transpose(1, 2).flatten(2, 3)
        return self.to_out[1](self.to_out[0](y))


class _FakeGelu(nn.Module):
    def __init__(self, c, h):
        super().__init__()
        self.proj = nn.Linear(c, h, bias=False)

    def forward(self, x):
        return F.gelu(self.proj(x))


class _FakeFF(nn.Module):
    def __init__(self, c, h):
        super().__init__()
        self.net = nn.ModuleList([_FakeGelu(c, h), nn.Identity(), nn.Linear(h, c, bias=False)])

    def forward(self, x):
        return self.net[2](self.net[1](self.net[0](x)))


class _FakeBlock(nn.Module):
    def __init__(self, c=8, r=4):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = _FakeNorm(c, r), _FakeNorm(c, r), _FakeNorm(c, r)
        self.attn1, self.attn2 = _FakeAttn(c), _FakeAttn(c)
        self.ff = _FakeFF(c, 4 * c)

    def forward(self, x, ctx):
        n, gt = self.norm1(x)
        x = x + gt * self.attn1(n)
        n, gt = self.norm2(x)
        x = x + gt * self.attn2(n, ctx)
        n, gt = self.norm3(x)
        return x + gt * self.ff(n)


def _run_fake(extra, bi=0, probe=False):
    torch.manual_seed(0)
    blk = _FakeBlock().eval()
    rec = g.Recorder()
    g.register_block_capture(rec, blk, bi, extra)
    pr = None
    if probe:
        rec.hook_sdpa_scope(blk.attn1, "L_attn1")
        rec.hook_sdpa_scope(blk.attn2, "L_attn2")
        pr = g.SdpaLogitProbe(rec)
        pr.install()
    rec.capture = True
    rec.running_on = True
    x = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(1))
    ctx = torch.randn(1, 3, 8, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        out = blk(x, ctx)
    if pr:
        pr.uninstall()
    rec.remove()
    return out, rec, blk, x, ctx


def test_block_capture_default_keys_match_legacy_block0():
    _, rec, _, x, _ = _run_fake(extra=False, bi=0)
    assert list(rec.tensors.keys()) == OLD_B0_KEYS
    assert torch.equal(rec.tensors["dit_b0_in_hidden"], x)


def test_block_capture_other_block_naming_and_extra_keys():
    _, rec, _, _, _ = _run_fake(extra=True, bi=15)
    keys = set(rec.tensors)
    legacy_as_b15 = {k.replace("dit_b0_", "dit_b15_") for k in OLD_B0_KEYS}
    assert legacy_as_b15 <= keys
    for want in ["norm1_lora_mid", "norm2_lora_mid", "norm3_lora_mid", "ff_pre_gelu",
                 "attn1_q", "attn1_k", "attn1_v", "attn1_q_normed", "attn1_k_normed", "attn1_pv",
                 "attn2_q", "attn2_k", "attn2_v", "attn2_q_normed", "attn2_k_normed", "attn2_pv"]:
        assert f"dit_b15_{want}" in keys, want
    assert rec.tensors["dit_b15_ff_pre_gelu"].shape == (1, 5, 32)      # 4c 幅
    assert rec.tensors["dit_b15_norm1_lora_mid"].shape == (1, 5, 4)    # LoRA rank 幅
    assert rec.tensors["dit_b15_attn2_k"].shape == (1, 3, 8)           # ctx 長
    assert rec.tensors["dit_b15_attn1_pv"].shape == (1, 5, 8)


def test_extra_capture_does_not_change_forward_output_bits():
    o0 = _run_fake(extra=False)[0]
    o1 = _run_fake(extra=True)[0]
    assert g.bitwise_equal(o0, o1)


def test_pv_capture_is_to_out_input():
    _, rec, blk, _, _ = _run_fake(extra=True)
    pv = rec.tensors["dit_b0_attn1_pv"]
    assert torch.equal(blk.attn1.to_out[0](pv), rec.tensors["dit_b0_attn1_out"])


def test_sdpa_probe_records_logit_keeps_output_and_restores():
    orig = F.scaled_dot_product_attention
    o0 = _run_fake(extra=False)[0]
    o1, rec, _, _, _ = _run_fake(extra=True, probe=True)
    assert F.scaled_dot_product_attention is orig        # uninstall で元に戻る
    assert g.bitwise_equal(o0, o1)                       # 出力 bit 不変
    assert set(rec.logit) == {"L_attn1", "L_attn2"}
    assert rec.logit["L_attn1"][2] == 1
    q = rec.tensors["dit_b0_attn1_q_normed"]             # [B,H,L,D] (norm 後)
    k = rec.tensors["dit_b0_attn1_k_normed"]
    lg = (q @ k.transpose(-1, -2)) / (q.shape[-1] ** 0.5)
    assert abs(float(rec.logit["L_attn1"][0]) - float(lg.max())) < 1e-6
    assert abs(float(rec.logit["L_attn1"][1]) - float(lg.min())) < 1e-6


def test_sdpa_probe_inactive_outside_phase():
    torch.manual_seed(0)
    blk = _FakeBlock().eval()
    rec = g.Recorder()
    rec.hook_sdpa_scope(blk.attn1, "L1")
    pr = g.SdpaLogitProbe(rec)
    pr.install()
    try:
        with torch.no_grad():
            blk(torch.randn(1, 5, 8), torch.randn(1, 3, 8))   # running_on False・phase None
        assert rec.logit == {}
        rec.phase = "step0_cond"
        with torch.no_grad():
            blk(torch.randn(1, 5, 8), torch.randn(1, 3, 8))
        assert "L1" in rec.logit
    finally:
        pr.uninstall()
        rec.remove()


def test_uninstall_sdpa_probe_cleanup_is_idempotent():
    orig = F.scaled_dot_product_attention
    pr = g.SdpaLogitProbe(g.Recorder())
    pr.install()
    assert F.scaled_dot_product_attention is not orig
    g.uninstall_sdpa_probe()
    g.uninstall_sdpa_probe()
    assert F.scaled_dot_product_attention is orig


def test_attn_logit_extrema_matches_naive_incl_chunking_and_scale():
    gen = torch.Generator().manual_seed(3)
    q = torch.randn(2, 5, 7, 4, generator=gen)
    k = torch.randn(2, 5, 9, 4, generator=gen)
    lg = (q @ k.transpose(-1, -2)) * 0.5
    for chunk in (1, 2, 5):
        mx, mn = g.attn_logit_extrema(q, k, scale=0.5, head_chunk=chunk)
        assert abs(float(mx) - float(lg.max())) < 1e-6 and abs(float(mn) - float(lg.min())) < 1e-6
    mx, _ = g.attn_logit_extrema(q, k)                         # 既定 scale = 1/sqrt(D) = 0.5 (D=4)
    assert abs(float(mx) - float(lg.max())) < 1e-6


def test_attn_logit_extrema_bool_mask_excludes_masked():
    q = torch.ones(1, 1, 2, 2)
    k = torch.tensor([[[[1.0, 1.0], [100.0, 100.0], [-100.0, -100.0]]]])
    mask = torch.tensor([[[[True, False, False]]]])            # 先頭 key だけ参加
    mx, mn = g.attn_logit_extrema(q, k, scale=1.0, attn_mask=mask)
    assert float(mx) == 2.0 and float(mn) == 2.0


def test_attn_logit_extrema_bf16_input_computed_in_fp32():
    q = (torch.ones(1, 1, 2, 4) * 200).to(torch.bfloat16)
    mx, _ = g.attn_logit_extrema(q, q, scale=1.0)
    assert mx.dtype == torch.float32
    assert float(mx) == 4 * 200.0 * 200.0                      # 160000 (bf16 では 65504 超の積も fp32 で保持)


def test_logit_running_to_stats():
    run, info = g.logit_running_to_stats({"a": [torch.tensor(3.0), torch.tensor(-7.0), 2]})
    assert run == {"a": 7.0}
    assert info["a"] == {"max": 3.0, "min": -7.0, "max_abs": 7.0, "calls": 2}
    acts = g.running_to_stats(run)
    assert acts["allsteps/a"]["max_abs"] == 7.0 and not acts["allsteps/a"]["fp16_overflow"]
    assert g.group_of("allsteps/dit/block00_attn1_logit") == "dit"
    assert g.group_of("allsteps/adapter/block0_self_logit") == "adapter"


def test_parse_capture_blocks():
    assert g.parse_capture_blocks("0") == [0]                  # 既定 = 従来どおり block0 のみ
    assert g.parse_capture_blocks("a2") == [0, 15, 25, 27]
    assert g.parse_capture_blocks("27,15,15") == [0, 15, 27]   # block0 は常に含める・重複除去・昇順
    assert g.parse_capture_blocks("0, 15 ,25,27") == [0, 15, 25, 27]
    for bad in ("28", "-1", "x"):
        with pytest.raises(ValueError):
            g.parse_capture_blocks(bad)


def test_dtypes_table_and_cli_defaults():
    assert g.DTYPES["fp32"] == ("float32", torch.float32)       # 既定は従来の "float32"
    assert g.DTYPES["bf16"] == ("bfloat16", torch.bfloat16)
    import inspect
    src = inspect.getsource(g.main)
    assert 'default="0"' in src and '"--extra-hooks"' in src and 'default="fp32"' in src


def test_gates_without_ref_and_vae_for_bf16():
    gates = g.evaluate_gates(1e-9, {"max_abs_diff": 0.5, "time_conv_total_calls_in_t1_decode": 0}, True, None,
                             vae_checked=False)
    assert set(gates) == {"sigma_selfcheck", "b0_ctx_equals_pos_adapter_out"}
    assert all(v["pass"] for v in gates.values())


# ============================================================
# Fable 必須修正 3 点 (tf-bf16 / --compare --common / 解放・引数検査)
# ============================================================
class _KwBlock(_FakeBlock):
    """kwargs (浮動小数 + 非 tensor) を受ける偽 block (実 DiT block の呼び方に近い)。"""

    def forward(self, x, ctx, temb=None, flag=None):
        return super().forward(x, ctx) + temb


def _tf_setup():
    torch.manual_seed(0)
    blocks = nn.ModuleList([_KwBlock(), _KwBlock(), _KwBlock()]).eval()
    rec = g.Recorder()
    # 通常 (fp32) 捕捉を先に登録 → deepcopy の hook 剥がしが効いているかも検証できる
    for bi in (0, 2):
        g.register_block_capture(rec, blocks[bi], bi, False)
    copies = []
    g.register_tf_bf16(rec, blocks, [0, 2], False, copies)
    return blocks, rec, copies


def test_cast_floats_only_floating_tensors():
    out = g.cast_floats((torch.ones(2), torch.ones(2, dtype=torch.int64), None, {"a": [torch.ones(1)]}), torch.bfloat16)
    assert out[0].dtype == torch.bfloat16 and out[1].dtype == torch.int64 and out[2] is None
    assert out[3]["a"][0].dtype == torch.bfloat16


def test_tf_bf16_saves_tfbf16_keys_and_is_bf16_precision():
    blocks, rec, copies = _tf_setup()
    x, ctx = torch.randn(1, 5, 8), torch.randn(1, 3, 8)
    rec.capture = True
    with torch.no_grad():
        out = blocks[0](x, ctx, temb=torch.tensor(0.5), flag="s")
    t = rec.tensors
    assert "dit_b0_out" in t and "dit_b0_tfbf16_out" in t and "dit_b2_tfbf16_in_hidden" not in t  # b2 は未実行
    # fp32 名は fp32 のまま (複製側が上書きしていない)
    assert torch.equal(t["dit_b0_out"], out)
    # tf 出力は bf16 丸め由来の差があり (bit 不一致)、かつ小さい
    d = (t["dit_b0_tfbf16_out"] - out).abs().max().item()
    assert 0 < d < 0.1
    # 入力は bf16 丸めされた fp32 入力
    assert torch.equal(t["dit_b0_tfbf16_in_hidden"], x.to(torch.bfloat16).float())


def test_tf_bf16_per_block_input_is_fp32_teacher_not_accumulated():
    blocks, rec, copies = _tf_setup()
    x, ctx = torch.randn(1, 5, 8), torch.randn(1, 3, 8)
    rec.capture = True
    with torch.no_grad():
        h0 = blocks[0](x, ctx, temb=torch.tensor(0.5))
        blocks[2](h0, ctx, temb=torch.tensor(0.5))
    # block2 の tf 入力 = fp32 の block0 出力を bf16 化したもの (tf block0 の出力ではない)
    assert torch.equal(rec.tensors["dit_b2_tfbf16_in_hidden"], h0.to(torch.bfloat16).float())


def test_tf_bf16_inactive_when_capture_off_and_no_default_change():
    blocks, rec, copies = _tf_setup()
    rec.capture = False
    with torch.no_grad():
        blocks[0](torch.randn(1, 5, 8), torch.randn(1, 3, 8), temb=torch.tensor(0.0))
    assert rec.tensors == {}


def test_tf_copy_has_no_hooks_and_is_bf16():
    blocks, rec, copies = _tf_setup()
    cp = copies[0]
    assert all(p.dtype == torch.bfloat16 for p in cp.parameters())
    # 複製側には tf 用 capture hook (register_block_capture 分) だけ → fp32 名の hook は残っていない
    cp2 = g.make_tf_block_copy(blocks[0])  # fp32 捕捉 hook + tf hook が付いた block を複製して剥がしを検証
    assert all(len(m._forward_hooks) == 0 and len(m._forward_pre_hooks) == 0 for m in cp2.modules())


def test_validate_args_rejects_tf_with_bf16_run():
    class A:
        capture_blocks = "0"; determinism = False; tf_bf16 = True; dtype = "bf16"
    assert g.validate_args(A) is not None
    A.dtype = "fp32"
    assert g.validate_args(A) is None


def test_compare_common_ignores_one_sided_keys():
    a = {"x": torch.ones(2), "y": torch.zeros(2), "only_a": torch.ones(1)}
    b = {"x": torch.ones(2), "y": torch.zeros(2), "only_b": torch.ones(1)}
    eq, diff, only, n = g.compare_common(a, b)
    assert eq and diff == [] and only == ["only_a", "only_b"] and n == 2
    # 共通キーが 1 bit でもずれれば FAIL
    b["y"] = torch.tensor([0.0, 1e-30])
    eq, diff, only, n = g.compare_common(a, b)
    assert not eq and diff == ["y"]
    # 共通 0 件は FAIL (空一致を許さない)
    assert g.compare_common({"a": torch.ones(1)}, {"b": torch.ones(1)})[0] is False


def test_cmd_compare_common_exit_semantics(tmp_path):
    from safetensors.torch import save_file
    pa, pb = str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors")
    save_file({"x": torch.ones(2), "extra": torch.ones(1)}, pa)
    save_file({"x": torch.ones(2)}, pb)
    assert g.cmd_compare(pa, pb, common=True) is True      # 片側のみは FAIL にしない
    assert g.cmd_compare(pa, pb, common=False) is False    # 従来動作は不変


def test_validate_args_rejects_determinism_with_a2():
    class A:
        capture_blocks = "a2"; determinism = True; tf_bf16 = False; dtype = "fp32"
    assert "determinism" in g.validate_args(A)
    A.capture_blocks = "0"
    assert g.validate_args(A) is None          # 既定 (block0 のみ) は従来どおり許可
    A.determinism = False; A.capture_blocks = "a2"
    assert g.validate_args(A) is None          # a2 単独は許可


def test_main_cli_rejects_determinism_a2(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--out-dir", "o", "--device", "cuda", "--determinism",
                                      "--capture-blocks", "a2"])
    with pytest.raises(SystemExit) as e:
        g.main()
    assert e.value.code == 2


def test_free_memory_releases_module_after_del():
    import weakref
    m = nn.Linear(4, 4)
    r = weakref.ref(m)
    holder = {"m": m}
    del m, holder
    g._free_memory()
    assert r() is None


def test_run_dump_source_has_no_cpu_offload():
    src = open(g.__file__, encoding="utf-8").read()
    assert '.to("cpu")' not in src and "_offload" not in src


class _RopeBlock(_FakeBlock):
    """位置引数 4 (image_rotary_emb) の dtype を記録する偽 block (Cosmos block と同じ位置渡し)。"""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, h, ctx, et, temb, rope, extra=None, mask=None):
        self.seen.append((h.dtype, rope[0].dtype, rope[1].dtype))
        return super().forward(h, ctx)


def test_tf_bf16_keeps_rope_fp32_and_handles_removable():
    blocks = nn.ModuleList([_RopeBlock()]).eval()
    rec = g.Recorder()
    copies = []
    hs = g.register_tf_bf16(rec, blocks, [0], False, copies)
    rec.capture = True
    rope = (torch.randn(5, 8), torch.randn(5, 8))
    with torch.no_grad():
        blocks[0](torch.randn(1, 5, 8), torch.randn(1, 3, 8), torch.randn(1, 8), torch.randn(1, 8), rope, None, None)
    assert copies[0].seen == [(torch.bfloat16, torch.float32, torch.float32)]
    for h in hs:
        h.remove()
    n_before = len(copies[0].seen)
    with torch.no_grad():
        blocks[0](torch.randn(1, 5, 8), torch.randn(1, 3, 8), torch.randn(1, 8), torch.randn(1, 8), rope, None, None)
    assert len(copies[0].seen) == n_before  # remove 後は tf コピーが走らない
