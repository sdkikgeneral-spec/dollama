# -*- coding: utf-8 -*-
"""Anima A2-P / P2: Cosmos (on-disk) → diffusers 名の対応表 (規則 + bf16 ビット完全一致の検証)。

背景: 自作 C++ ローダ (K5) は on-disk (anima-base-v1.0.safetensors・685 tensor・BF16) を直に読む。一方 golden / 模擬 (P3) の
キー・hook 名は diffusers (diffusers_anima の CosmosTransformer3DModel + llm_adapter) 側の名前。両者の 1:1 対応を
「規則で書き換え → 研究機で実 tensor の bf16 ビット完全一致で検証」して JSON にする (anima_name_map.json)。

規則の根拠 (開発機に diffusers が無いため推定。研究機で検証する前提):
  (a) diffusers の scripts/convert_cosmos_to_diffusers.py の Cosmos-2.0 用 rename 辞書 (記憶に基づく):
        blocks→transformer_blocks / self_attn→attn1 / cross_attn→attn2 / q_proj,k_proj,v_proj→to_q,to_k,to_v /
        output_proj→to_out.0 / q_norm,k_norm→norm_q,norm_k / mlp.layer1→ff.net.0.proj / mlp.layer2→ff.net.2 /
        adaln_modulation_self_attn.{1,2}→norm1.linear_{1,2} / adaln_modulation_cross_attn.{1,2}→norm2.linear_{1,2} /
        adaln_modulation_mlp.{1,2}→norm3.linear_{1,2} / t_embedder.1→time_embed.t_embedder /
        t_embedding_norm→time_embed.norm / x_embedder.proj.1→patch_embed.proj /
        final_layer.adaln_modulation.{1,2}→norm_out.linear_{1,2} / final_layer.linear→proj_out
  (b) golden スクリプト (dollma_dump_anima_golden.py) が実際に hook している diffusers 側の属性パスと整合:
        tr.core.transformer_blocks[i].{attn1,attn2}.{to_q,to_k,to_v,norm_q,norm_k,to_out[0]} / .ff.net[0].proj / .ff.net[2] /
        .norm{1,2,3}.{linear_1,linear_2} / tr.core.norm_out.linear_1 / tr.llm_adapter.blocks[i].{self_attn,cross_attn}.{q,k,v,o}_proj /
        .mlp[0] / .mlp[2]  (adapter の属性名は on-disk と同一 = 名前変換は接頭辞のみ)
  (c) docs/logs/anima-a2/a2-0/anima_weight_range.json の 685 名 (形状) : 規則が全 685 件を一意に写せること (selftest / test)。
  推定のままの点: (1) diffusers_anima の transformer wrapper が DiT を `core.` 下・adapter を `llm_adapter.` 下に置くこと
  (golden の `tr.core` / `tr.llm_adapter` から。state_dict 上の実接頭辞は研究機で自動検出して JSON に記録する)、
  (2) time_embed / patch_embed の命名 (b の golden が hook していない部分は (a) の記憶のみ)、
  (3) 名前変換以外の変換 (reshape・分割・転置) が無いこと → 実行時に bf16 ビット比較で検証し、あれば FAIL で列挙。

実行 (開発機・重み不要: 規則が 685 名を一意に写せるかだけ):
  py -3.12 scripts/dollma_anima_name_map.py --names-json docs/logs/anima-a2/a2-0/anima_weight_range.json
実行 (研究機 CPU・bf16 のまま load。diffusers_anima は研究機の anima venv にだけあるので
 `models/anima/.venv/Scripts/python.exe` で走らせる):
  models/anima/.venv/Scripts/python.exe scripts/dollma_anima_name_map.py --ckpt <anima-base-v1.0.safetensors> --out-dir <dir> [--names-json ...]
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

RULES_VERSION = 1
ONDISK_PREFIX = "net."

# block 内部の書き換え (on-disk の block 内相対名 → diffusers の block 内相対名)。完全一致で引く (部分置換の順序問題を避ける)。
_BLOCK_INNER = {}
for _i, _kind in ((1, "self_attn"), (2, "cross_attn"), (3, "mlp")):
    _norm = f"norm{_i}"
    _src = f"adaln_modulation_{_kind}"
    _BLOCK_INNER[f"{_src}.1.weight"] = f"{_norm}.linear_1.weight"
    _BLOCK_INNER[f"{_src}.2.weight"] = f"{_norm}.linear_2.weight"
for _src_attn, _dst_attn in (("self_attn", "attn1"), ("cross_attn", "attn2")):
    for _s, _d in (("q_proj", "to_q"), ("k_proj", "to_k"), ("v_proj", "to_v"), ("output_proj", "to_out.0")):
        _BLOCK_INNER[f"{_src_attn}.{_s}.weight"] = f"{_dst_attn}.{_d}.weight"
    _BLOCK_INNER[f"{_src_attn}.q_norm.weight"] = f"{_dst_attn}.norm_q.weight"
    _BLOCK_INNER[f"{_src_attn}.k_norm.weight"] = f"{_dst_attn}.norm_k.weight"
_BLOCK_INNER["mlp.layer1.weight"] = "ff.net.0.proj.weight"
_BLOCK_INNER["mlp.layer2.weight"] = "ff.net.2.weight"

# block 外 (DiT 本体) の完全一致表
_CORE_TOP = {
    "t_embedder.1.linear_1.weight": "time_embed.t_embedder.linear_1.weight",
    "t_embedder.1.linear_2.weight": "time_embed.t_embedder.linear_2.weight",
    "t_embedding_norm.weight": "time_embed.norm.weight",
    "x_embedder.proj.1.weight": "patch_embed.proj.weight",
    "final_layer.adaln_modulation.1.weight": "norm_out.linear_1.weight",
    "final_layer.adaln_modulation.2.weight": "norm_out.linear_2.weight",
    "final_layer.linear.weight": "proj_out.weight",
}


class UnmappedName(KeyError):
    """規則で写せない on-disk 名 (名前変換以外が要る・または未知の tensor)。"""


def cosmos_to_diffusers(name):
    """on-disk 名 → (root, rel)。root は "core" (DiT 本体) か "llm_adapter"。

    diffusers_anima の transformer wrapper 上の完全名は f"{root}.{rel}" の見込み (実接頭辞は検証時に自動検出)。
    写せない名前は UnmappedName。
    """
    n = name[len(ONDISK_PREFIX):] if name.startswith(ONDISK_PREFIX) else name
    if n.startswith("llm_adapter."):
        return "llm_adapter", n[len("llm_adapter."):]            # adapter は属性名が on-disk と同一
    m = re.match(r"^blocks\.(\d+)\.(.+)$", n)
    if m:
        inner = _BLOCK_INNER.get(m.group(2))
        if inner is None:
            raise UnmappedName(name)
        return "core", f"transformer_blocks.{m.group(1)}.{inner}"
    top = _CORE_TOP.get(n)
    if top is None:
        raise UnmappedName(name)
    return "core", top


def diffusers_to_cosmos(root, rel):
    """逆写像 (往復テスト用)。"""
    if root == "llm_adapter":
        return ONDISK_PREFIX + "llm_adapter." + rel
    m = re.match(r"^transformer_blocks\.(\d+)\.(.+)$", rel)
    if m:
        inv = {v: k for k, v in _BLOCK_INNER.items()}
        inner = inv.get(m.group(2))
        if inner is None:
            raise UnmappedName(rel)
        return f"{ONDISK_PREFIX}blocks.{m.group(1)}.{inner}"
    inv = {v: k for k, v in _CORE_TOP.items()}
    if rel not in inv:
        raise UnmappedName(rel)
    return ONDISK_PREFIX + inv[rel]


def build_name_map(names):
    """on-disk 名の列 → {on-disk: (root, rel)}。未対応と衝突 (2 つが同じ diffusers 名) を検出して返す。

    戻り: (mapping, unmapped(list), collisions(dict diffusers_full → [on-disk,...]))
    """
    mapping, unmapped, rev = {}, [], {}
    for n in names:
        try:
            mapping[n] = cosmos_to_diffusers(n)
        except UnmappedName:
            unmapped.append(n)
            continue
        rev.setdefault(mapping[n], []).append(n)
    collisions = {f"{r}.{rel}": v for (r, rel), v in rev.items() if len(v) > 1}
    return mapping, unmapped, collisions


def detect_prefixes(diffusers_keys, mapping):
    """diffusers 側 state_dict のキー集合から root → 実接頭辞を決める (最も多く当たる候補)。

    候補: core = ["core.", "", "transformer.core.", "transformer."] / llm_adapter = ["llm_adapter.", "transformer.llm_adapter.", ""]
    戻り: {"core": prefix, "llm_adapter": prefix}
    """
    cands = {"core": ["core.", "", "transformer.core.", "transformer."],
             "llm_adapter": ["llm_adapter.", "transformer.llm_adapter.", ""]}
    keys = set(diffusers_keys)
    out = {}
    for root, cl in cands.items():
        rels = [rel for (r, rel) in mapping.values() if r == root]
        best = max(cl, key=lambda p: sum(1 for rel in rels if (p + rel) in keys))
        out[root] = best
    return out


def verify_against_state_dict(ondisk, diffusers_sd, mapping):
    """on-disk tensor 群と diffusers state_dict の 1:1・bf16 ビット完全一致を検証する (torch tensor の dict を受ける)。

    ondisk / diffusers_sd: {name: torch.Tensor}。両方 bf16 のまま比較 (view(int16) 同値)。
    戻り: dict(ok, entries{on-disk: {...}}, fails[list of {name, reason}], prefixes, diffusers_only[list])
    """
    import torch
    prefixes = detect_prefixes(diffusers_sd.keys(), mapping)
    entries, fails, used = {}, [], set()
    for name, w in ondisk.items():
        if name not in mapping:
            fails.append({"name": name, "reason": "規則で写せない (名前変換以外が必要・または未知の tensor)"})
            continue
        root, rel = mapping[name]
        dname = prefixes[root] + rel
        e = {"diffusers": dname, "root": root, "shape": list(w.shape), "dtype": str(w.dtype)}
        d = diffusers_sd.get(dname)
        if d is None:
            e["bit_exact"] = False
            fails.append({"name": name, "reason": f"diffusers 側に {dname} が無い"})
        elif list(d.shape) != list(w.shape):
            e["bit_exact"] = False
            e["diffusers_shape"] = list(d.shape)
            fails.append({"name": name, "reason": f"形状が違う on-disk {list(w.shape)} vs diffusers {list(d.shape)} (reshape/分割/転置の疑い)"})
        elif d.dtype != w.dtype:
            e["bit_exact"] = False
            e["diffusers_dtype"] = str(d.dtype)
            fails.append({"name": name, "reason": f"dtype が違う on-disk {w.dtype} vs diffusers {d.dtype} (bf16 のまま load できていない)"})
        else:
            same = bool(torch.equal(d.contiguous().view(torch.int16), w.contiguous().view(torch.int16)))
            e["bit_exact"] = same
            if not same:
                fails.append({"name": name, "reason": "同形状だが bit 不一致 (変換 or 転置の疑い)"})
        if d is not None:
            used.add(dname)                 # 不一致でも対応先として使用済みにする (diffusers_only の重複報告を防ぐ)
        entries[name] = e
    only = sorted(k for k in diffusers_sd if k not in used)
    return {"ok": not fails and len(entries) == len(ondisk), "entries": entries, "fails": fails,
            "prefixes": prefixes, "diffusers_only": only}


def load_ondisk_bf16(path):
    """on-disk safetensors を bf16 のまま全 tensor 読む (torch)。"""
    from safetensors import safe_open
    out = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k)
    return out


def load_diffusers_transformer_sd(ckpt):
    """diffusers_anima で bf16 のまま CPU load した transformer の state_dict ({名: tensor})。

    ロードは scripts/dollma_probe_anima.py の load_anima_pipe を再利用 (TE/VAE も一緒に載る = 重い・RAM 数 GB)。
    """
    import dollma_probe_anima as P
    import gc
    pipe = P.load_anima_pipe(ckpt, device="cpu", dtype="bfloat16")
    sd = {k: v.detach() for k, v in pipe.transformer.state_dict().items()}
    del pipe                                 # TE/VAE を手放す (transformer の tensor は sd が参照を持つので残る)
    gc.collect()
    return sd


def selftest():
    ok = True
    ok &= cosmos_to_diffusers("net.blocks.3.self_attn.q_proj.weight") == ("core", "transformer_blocks.3.attn1.to_q.weight")
    ok &= cosmos_to_diffusers("net.blocks.3.adaln_modulation_cross_attn.1.weight") == ("core", "transformer_blocks.3.norm2.linear_1.weight")
    ok &= cosmos_to_diffusers("net.llm_adapter.blocks.0.mlp.2.bias") == ("llm_adapter", "blocks.0.mlp.2.bias")
    try:
        cosmos_to_diffusers("net.unknown.weight")
        ok = False
    except UnmappedName:
        pass
    print("[name_map selftest]", "PASS" if ok else "FAIL")
    return bool(ok)


def _names_from_json(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return [t["name"] for t in d["tensors"]], {t["name"]: t["shape"] for t in d["tensors"]}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")        # cp932 コンソールで Σ / ⊙ が落ちないように
    ap = argparse.ArgumentParser(description="Anima A2-P P2: Cosmos→diffusers 名対応表")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--names-json", dest="names_json", default=None,
                    help="anima_weight_range.json (685 名・重み不要で規則の被覆と一意性だけ確認)")
    ap.add_argument("--ckpt", default=None, help="元 checkpoint (研究機・bf16 ビット検証)")
    ap.add_argument("--out-dir", dest="out_dir", default=None)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)

    names, shapes = None, None
    if a.names_json:
        names, shapes = _names_from_json(a.names_json)
        mapping, unmapped, coll = build_name_map(names)
        print(f"[name_map] 規則被覆: {len(mapping)}/{len(names)} 件・未対応 {len(unmapped)}・衝突 {len(coll)}")
        for u in unmapped:
            print(f"  UNMAPPED {u}")
        for k, v in coll.items():
            print(f"  COLLISION {k} <- {v}")
        if unmapped or coll or len(set(mapping.values())) != len(names):
            sys.exit(1)
        if not a.ckpt:
            sys.exit(0)
    if not a.ckpt or not a.out_dir:
        ap.error("--ckpt と --out-dir が必要 (--names-json だけなら規則被覆の確認のみ)")

    import time
    t0 = time.time()
    # RAM 節約: diffusers 側を先に load → state_dict だけ退避 → pipe 解放 → それから on-disk bf16 を load
    sd = load_diffusers_transformer_sd(a.ckpt)
    ondisk = load_ondisk_bf16(a.ckpt)
    mapping, unmapped, coll = build_name_map(list(ondisk.keys()))
    if names is not None and set(names) != set(ondisk):
        print(f"[name_map] 警告: names-json ({len(names)}) と ckpt ({len(ondisk)}) の名前集合が違う")
    res = verify_against_state_dict(ondisk, sd, mapping)
    for c, v in coll.items():
        res["fails"].append({"name": str(v), "reason": f"diffusers 名の衝突 {c}"})
        res["ok"] = False
    os.makedirs(a.out_dir, exist_ok=True)
    out = {"rules_version": RULES_VERSION, "ckpt": a.ckpt, "n_ondisk": len(ondisk), "n_diffusers_sd": len(sd),
           "ok": res["ok"], "prefixes": res["prefixes"], "n_bit_exact": sum(1 for e in res["entries"].values() if e.get("bit_exact")),
           "fails": res["fails"], "diffusers_only": res["diffusers_only"], "elapsed_sec": round(time.time() - t0, 1),
           "map": {k: {"diffusers": e["diffusers"], "shape": e["shape"], "dtype": e["dtype"], "bit_exact": e.get("bit_exact", False)}
                   for k, e in res["entries"].items()}}
    with open(os.path.join(a.out_dir, "anima_name_map.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[name_map] 685 件 1:1・bf16 bit 一致: {out['n_bit_exact']}/{len(ondisk)}  接頭辞={res['prefixes']}  "
          f"diffusers のみ {len(res['diffusers_only'])} 件")
    for fl in res["fails"][:50]:
        print(f"  FAIL {fl['name']}: {fl['reason']}")
    donly = res["diffusers_only"]
    if donly:
        # diffusers 側にだけある tensor (buffer を除いても残る parameter 等) = 未対応の重みの可能性。ok は変えず WARN で目立たせる
        print(f"  WARN diffusers_only {len(donly)} 件 (先頭 20): {donly[:20]}")
    print("[name_map]", ("PASS" if res["ok"] else "FAIL") + (f" (WARN: diffusers_only {len(donly)} 件)" if donly else ""))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
