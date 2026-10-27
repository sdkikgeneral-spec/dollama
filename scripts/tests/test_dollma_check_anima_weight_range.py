# -*- coding: utf-8 -*-
"""dollma_check_anima_weight_range.py の純関数テスト (重み非依存・合成 safetensors を使う)。

実行 (torch 依存のため 3.12):
  py -3.12 -m pytest scripts/tests/test_dollma_check_anima_weight_range.py -q
"""
import json
import os
import sys

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import dollma_check_anima_weight_range as w


def test_selftest_all_pass():
    assert w.selftest() is True


@pytest.mark.parametrize("name,cat", [
    ("net.blocks.0.adaln_modulation_self_attn.1.weight", "adaln_linear_1"),
    ("net.blocks.9.adaln_modulation_cross_attn.2.weight", "adaln_linear_2"),
    ("net.blocks.9.adaln_modulation_mlp.1.weight", "adaln_linear_1"),
    ("net.final_layer.adaln_modulation.2.weight", "final_layer"),
    ("net.final_layer.linear.weight", "final_layer"),
    ("net.blocks.1.cross_attn.q_norm.weight", "qk_norm_weight"),
    ("net.t_embedding_norm.weight", "time_embed_norm"),
    ("net.llm_adapter.embed.weight", "adapter_embed"),
    ("net.llm_adapter.blocks.2.self_attn.k_norm.weight", "adapter_norm_weight"),
    ("net.llm_adapter.blocks.2.mlp.2.weight", "adapter_linear"),
    ("net.blocks.2.mlp.layer1.weight", "dit_linear_mlp"),
    ("net.blocks.2.self_attn.output_proj.weight", "dit_linear_attn"),
    ("net.unknown.weight", "other"),
])
def test_classify(name, cat):
    assert w.classify_tensor(name) == cat


def test_every_category_listed():
    # classify が返しうる種別は CATEGORIES に全部載っている (aggregate の KeyError 防止)
    names = ["net.blocks.0.adaln_modulation_mlp.1.weight", "net.blocks.0.adaln_modulation_mlp.2.weight",
             "net.final_layer.linear.weight", "net.blocks.0.self_attn.q_norm.weight",
             "net.t_embedding_norm.weight", "net.t_embedder.1.linear_1.weight", "net.x_embedder.proj.1.weight",
             "net.llm_adapter.embed.weight", "net.llm_adapter.norm.weight", "net.llm_adapter.out_proj.bias",
             "net.blocks.0.self_attn.q_proj.weight", "net.blocks.0.mlp.layer2.weight", "net.zzz"]
    got = {w.classify_tensor(n) for n in names}
    assert got <= set(w.CATEGORIES)
    assert got == set(w.CATEGORIES)


def test_tensor_range_stats_counts():
    t = torch.tensor([0.0, 1.0, 3e-5, 1e-8, 70000.0, -70000.0, 65504.0])
    s = w.tensor_range_stats(t)
    assert s["n_exact_zero"] == 1
    assert s["n_gt_fp16max"] == 2          # 65504 ちょうどは含まない
    assert s["n_subnormal"] == 2           # 3e-5 と 1e-8
    assert s["n_zeroing"] == 1             # 1e-8 のみ (< 5.96e-8)
    assert s["n_cast_inf"] == 2 and s["n_cast_zero"] == 1
    assert s["nz_min_abs"] == pytest.approx(1e-8)
    assert s["max_abs"] == 70000.0


def test_bf16_in_normal_range_casts_exactly():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(10000, generator=g)
    x = torch.where(x.abs() < 0.01, torch.full_like(x, 0.01), x).to(torch.bfloat16)
    s = w.tensor_range_stats(x)
    assert s["n_cast_inexact"] == 0 and not w.risky(s)


def test_merge_and_aggregate():
    a = w.tensor_range_stats(torch.tensor([1e-8, 2.0]))
    b = w.tensor_range_stats(torch.tensor([0.5, 70000.0]))
    rows = [dict(name="x", category="adaln_linear_1", dtype="BF16", shape=[2], **a),
            dict(name="y", category="adaln_linear_1", dtype="BF16", shape=[2], **b)]
    by_cat, total = w.aggregate(rows)
    c = by_cat["adaln_linear_1"]
    assert c["n_tensors"] == 2 and c["numel"] == 4
    assert c["n_gt_fp16max"] == 1 and c["n_zeroing"] == 1
    assert c["nz_min_abs"] == pytest.approx(1e-8) and c["max_abs"] == 70000.0
    assert total["numel"] == 4


def test_header_and_end_to_end(tmp_path):
    from safetensors.torch import save_file
    tensors = {
        "net.blocks.0.adaln_modulation_self_attn.1.weight": (torch.ones(4, 4) * 0.5).to(torch.bfloat16),
        "net.blocks.0.self_attn.q_norm.weight": torch.tensor([1.0, 1e-8, 70000.0, 0.0]).to(torch.bfloat16),
        "net.llm_adapter.embed.weight": torch.zeros(3, 2).to(torch.float16),
    }
    p = str(tmp_path / "m.safetensors")
    save_file(tensors, p)
    h = w.read_safetensors_header(p)
    assert h["net.blocks.0.adaln_modulation_self_attn.1.weight"] == {"dtype": "BF16", "shape": [4, 4]}
    assert h["net.llm_adapter.embed.weight"]["dtype"] == "F16"
    out = str(tmp_path / "out")
    total = w.run_check(p, out)
    assert total["n_tensors"] == 3
    with open(os.path.join(out, "anima_weight_range.json"), encoding="utf-8") as f:
        j = json.load(f)
    assert j["on_disk_dtype"] == {"BF16": 2, "F16": 1}
    assert j["by_category"]["qk_norm_weight"]["n_gt_fp16max"] == 1
    assert j["by_category"]["qk_norm_weight"]["n_zeroing"] == 1
    assert j["by_category"]["adaln_linear_1"]["n_gt_fp16max"] == 0
    assert len(j["tensors"]) == 3
    txt = open(os.path.join(out, "anima_weight_range_summary.txt"), encoding="utf-8").read()
    assert "q_norm.weight" in txt and "on-disk dtype: BF16=2, F16=1" in txt


def test_header_rejects_garbage(tmp_path):
    p = tmp_path / "bad.safetensors"
    p.write_bytes(b"\xff" * 8 + b"x")
    with pytest.raises(ValueError):
        w.read_safetensors_header(str(p))
