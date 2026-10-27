# -*- coding: utf-8 -*-
"""dollma_anima_name_map.py のテスト (規則は合成/685 名 JSON・検証は合成 bf16 tensor)。

実行: py -3.12 -m pytest scripts/tests/test_dollma_anima_name_map.py -q
"""
import os
import sys

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import dollma_anima_name_map as M

_WR = os.path.join(os.path.dirname(_SCRIPTS), "docs", "logs", "anima-a2", "a2-0", "anima_weight_range.json")


def test_selftest():
    assert M.selftest()


@pytest.mark.parametrize("src,dst", [
    ("net.blocks.0.adaln_modulation_self_attn.1.weight", ("core", "transformer_blocks.0.norm1.linear_1.weight")),
    ("net.blocks.5.adaln_modulation_self_attn.2.weight", ("core", "transformer_blocks.5.norm1.linear_2.weight")),
    ("net.blocks.5.adaln_modulation_cross_attn.1.weight", ("core", "transformer_blocks.5.norm2.linear_1.weight")),
    ("net.blocks.27.adaln_modulation_mlp.2.weight", ("core", "transformer_blocks.27.norm3.linear_2.weight")),
    ("net.blocks.1.self_attn.k_proj.weight", ("core", "transformer_blocks.1.attn1.to_k.weight")),
    ("net.blocks.1.self_attn.output_proj.weight", ("core", "transformer_blocks.1.attn1.to_out.0.weight")),
    ("net.blocks.1.cross_attn.q_norm.weight", ("core", "transformer_blocks.1.attn2.norm_q.weight")),
    ("net.blocks.1.cross_attn.v_proj.weight", ("core", "transformer_blocks.1.attn2.to_v.weight")),
    ("net.blocks.2.mlp.layer1.weight", ("core", "transformer_blocks.2.ff.net.0.proj.weight")),
    ("net.blocks.2.mlp.layer2.weight", ("core", "transformer_blocks.2.ff.net.2.weight")),
    ("net.final_layer.adaln_modulation.1.weight", ("core", "norm_out.linear_1.weight")),
    ("net.final_layer.linear.weight", ("core", "proj_out.weight")),
    ("net.t_embedder.1.linear_2.weight", ("core", "time_embed.t_embedder.linear_2.weight")),
    ("net.t_embedding_norm.weight", ("core", "time_embed.norm.weight")),
    ("net.x_embedder.proj.1.weight", ("core", "patch_embed.proj.weight")),
    ("net.llm_adapter.embed.weight", ("llm_adapter", "embed.weight")),
    ("net.llm_adapter.blocks.3.self_attn.q_norm.weight", ("llm_adapter", "blocks.3.self_attn.q_norm.weight")),
])
def test_rules(src, dst):
    assert M.cosmos_to_diffusers(src) == dst
    assert M.diffusers_to_cosmos(*dst) == src             # 逆写像


@pytest.mark.parametrize("bad", ["net.blocks.0.self_attn.q_proj.bias", "net.blocks.0.foo.weight", "net.mystery.weight",
                                 "net.t_embedder.0.linear_1.weight"])
def test_unmapped(bad):
    with pytest.raises(M.UnmappedName):
        M.cosmos_to_diffusers(bad)


@pytest.mark.skipif(not os.path.isfile(_WR), reason="anima_weight_range.json が無い")
def test_covers_all_685_names_injectively():
    names, shapes = M._names_from_json(_WR)
    assert len(names) == 685
    mapping, unmapped, coll = M.build_name_map(names)
    assert unmapped == [] and coll == {}
    assert len(set(mapping.values())) == 685
    # 往復で元の名前に戻る
    assert all(M.diffusers_to_cosmos(*mapping[n]) == n for n in names)
    # block は 1 つあたり 20 tensor (adaLN 6 + attn 12 + mlp 2) × 28 block
    assert sum(1 for n in names if n.startswith("net.blocks.")) == 28 * 20
    n_core = sum(1 for r, _ in mapping.values() if r == "core")
    n_ad = sum(1 for r, _ in mapping.values() if r == "llm_adapter")
    assert n_core + n_ad == 685 and n_core == 28 * 20 + 7 and n_ad == 118


def _synthetic(ondisk_names):
    g = torch.Generator().manual_seed(0)
    return {n: torch.randn(4, 3, generator=g).to(torch.bfloat16) for n in ondisk_names}


NAMES = ["net.blocks.0.self_attn.q_proj.weight", "net.blocks.0.mlp.layer1.weight", "net.final_layer.linear.weight",
         "net.llm_adapter.blocks.0.mlp.0.bias", "net.x_embedder.proj.1.weight"]


def _diffusers_side(ondisk, mapping, core_prefix="core.", ad_prefix="llm_adapter."):
    sd = {}
    for n, w in ondisk.items():
        root, rel = mapping[n]
        sd[(core_prefix if root == "core" else ad_prefix) + rel] = w.clone()
    return sd


def test_verify_ok_and_prefix_detection():
    ondisk = _synthetic(NAMES)
    mapping, un, co = M.build_name_map(NAMES)
    assert not un and not co
    for cp in ("core.", ""):
        sd = _diffusers_side(ondisk, mapping, core_prefix=cp)
        sd["core.rope.buf"] = torch.zeros(1)          # diffusers にだけある tensor は diffusers_only に出る
        res = M.verify_against_state_dict(ondisk, sd, mapping)
        assert res["ok"], res["fails"]
        assert res["prefixes"]["core"] == cp
        assert all(e["bit_exact"] for e in res["entries"].values())
        assert res["diffusers_only"] == ["core.rope.buf"]


def test_verify_detects_bit_diff_shape_dtype_missing():
    ondisk = _synthetic(NAMES)
    mapping, _, _ = M.build_name_map(NAMES)
    sd = _diffusers_side(ondisk, mapping)
    # 1 ビット違い
    k = "core.transformer_blocks.0.attn1.to_q.weight"
    t = sd[k].clone().view(torch.int16)
    t[0, 0] ^= 1
    sd[k] = t.view(torch.bfloat16)
    # 転置 (形状違い)
    sd["core.transformer_blocks.0.ff.net.0.proj.weight"] = sd["core.transformer_blocks.0.ff.net.0.proj.weight"].t().contiguous()
    # dtype 違い
    sd["llm_adapter.blocks.0.mlp.0.bias"] = sd["llm_adapter.blocks.0.mlp.0.bias"].float()
    # 欠落
    del sd["core.patch_embed.proj.weight"]
    res = M.verify_against_state_dict(ondisk, sd, mapping)
    assert not res["ok"]
    reasons = {f["name"]: f["reason"] for f in res["fails"]}
    assert "bit 不一致" in reasons["net.blocks.0.self_attn.q_proj.weight"]
    assert "形状" in reasons["net.blocks.0.mlp.layer1.weight"]
    assert "dtype" in reasons["net.llm_adapter.blocks.0.mlp.0.bias"]
    assert "無い" in reasons["net.x_embedder.proj.1.weight"]
    assert len(res["fails"]) == 4


def test_verify_unmapped_name_fails():
    ondisk = _synthetic(NAMES + ["net.mystery.weight"])
    mapping, unmapped, _ = M.build_name_map(list(ondisk))
    assert unmapped == ["net.mystery.weight"]
    sd = _diffusers_side({n: ondisk[n] for n in NAMES}, mapping)
    res = M.verify_against_state_dict(ondisk, sd, mapping)
    assert not res["ok"] and res["fails"][0]["name"] == "net.mystery.weight"
