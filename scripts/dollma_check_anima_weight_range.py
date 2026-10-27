#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dollma_check_anima_weight_range.py — Anima A2-0: 重みレンジ検査 (BF16 → FP16 変換の安全性)。

目的 (計画: Anima A2「FP32 残差 + FP16 演算」方式の前提確認):
  Anima の DiT + llm_adapter は on-disk BF16。自作 CUDA は FP16 GEMM を流用するため BF16 → FP16 変換ロードをする。
  BF16 は FP32 と同じ指数 8 bit なので、FP16 (指数 5 bit) の範囲外 (|w|>65504 = inf・サブノーマル・0 化) が
  重みに有るかを全 tensor について数える。正規範囲内なら BF16 → FP16 は誤差ゼロ (仮数 7 bit ⊂ 10 bit)。

出力 (--out-dir):
  anima_weight_range.json         全 tensor の行 + tensor 種別別の集計 + 全体合計 + on-disk dtype 集計
  anima_weight_range_summary.txt  人間向け要約 (dtype・全体件数・種別表・要注意 tensor)

数え方 (2 系統を併記する。推測で決めた定義は下記):
  仕様閾値 (依頼どおりの絶対値閾値):
    n_gt_fp16max    = |w| > 65504                (FP16 で inf になる側)
    n_subnormal     = 0 < |w| < 6.1035e-5 (2^-14) (FP16 サブノーマル = 精度が落ちる側。0 化分も含む)
    n_zeroing       = 0 < |w| < 5.96e-8  (2^-24)  (FP16 で 0 になる側の目安)
  実キャスト結果 (w.to(float16) を実際に行った結果・RNE):
    n_cast_inf      = 有限な w が half で inf になった件数 (RNE なので 65520 以上。n_gt_fp16max より少し少ない)
    n_cast_zero     = w != 0 だが half で 0 になった件数 (RNE なので 2^-25 以下)
    n_cast_inexact  = half(w) を float に戻して w と一致しない件数 (BF16 起源なら正規範囲内は 0 のはず)
  n_exact_zero = w == 0 の件数 (0 化の対象外)。n_nonfinite = 元から NaN/Inf の件数 (あってはならない)。
  nz_min_abs / max_abs = 非零 |w| の最小・最大 (FP32 に上げた値)。

tensor 種別 (classify_tensor・on-disk キー名 `net.blocks.N.…` / `net.llm_adapter.…` で判定・`net.` 等の接頭辞は無視):
  adaln_linear_1 / adaln_linear_2      各 block の adaln_modulation_{self_attn,cross_attn,mlp}.1 / .2 (AdaLN-LoRA)
  final_layer                          final_layer.* (adaln_modulation.1/.2 と linear の全部)
  qk_norm_weight                       DiT の q_norm / k_norm weight (head 128 幅)
  time_embed_norm                      t_embedding_norm.weight
  time_embed_linear                    t_embedder.1.linear_1 / linear_2
  patch_embed                          x_embedder.proj.1.weight
  adapter_embed                        llm_adapter.embed.weight
  adapter_norm_weight                  llm_adapter の RMSNorm weight (norm_* / q_norm / k_norm / 最終 norm)
  adapter_linear                       llm_adapter の Linear (q/k/v/o_proj・mlp・out_proj の weight と bias)
  dit_linear_attn                      DiT の q/k/v/output_proj (self / cross)
  dit_linear_mlp                       DiT の mlp.layer1 / layer2
  other                                上記以外 (出たら要確認)

使い方 (研究機・anima venv の python。CPU のみ・GPU 不要):
  models/anima/.venv/Scripts/python.exe scripts/dollma_check_anima_weight_range.py ^
      --weights models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors ^
      --out-dir <作業ツリー外の出力先>
  --selftest = 重み不要の純関数テスト。

メモリ: tensor を 1 つずつ読む (最大 = embed 32128x1024 or mlp 8192x2048 ≈ 数十 M 要素・FP32 化で ~200MB)。
ディスク書込: 数百 KB のみ。torch 依存 (safetensors ヘッダは自前でパースして on-disk dtype を記録)。
"""

import argparse
import json
import os
import re
import struct
import sys
import time
from collections import OrderedDict

import torch

FP16_MAX = 65504.0
FP16_MIN_NORMAL = 6.103515625e-05    # 2^-14
FP16_ZEROING = 5.96e-08              # 依頼の 0 化閾値 (≈ 2^-24 = FP16 最小サブノーマル)
DEFAULT_WEIGHTS = "models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors"

CATEGORIES = [
    "adaln_linear_1", "adaln_linear_2", "final_layer", "qk_norm_weight",
    "time_embed_norm", "time_embed_linear", "patch_embed",
    "adapter_embed", "adapter_norm_weight", "adapter_linear",
    "dit_linear_attn", "dit_linear_mlp", "other",
]


# ============================================================
# 純関数 (重み不要・pytest 対象)
# ============================================================
def read_safetensors_header(path):
    """safetensors ヘッダ (8 byte LE 長 + JSON) を読み、{name: {dtype, shape}} を返す (順序はファイル順)。"""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n <= 0 or n > (1 << 28):
            raise ValueError(f"safetensors ヘッダ長が不正: {n}")
        h = json.loads(f.read(n).decode("utf-8"))
    out = OrderedDict()
    for k, v in h.items():
        if k == "__metadata__":
            continue
        out[k] = {"dtype": v["dtype"], "shape": list(v["shape"])}
    return out


def classify_tensor(name):
    """on-disk キー名 → tensor 種別 (docstring 参照)。`net.` 等の接頭辞は無視する。"""
    m = re.search(r"(?:^|\.)llm_adapter\.(.+)$", name)
    if m:
        tail = m.group(1)
        if tail == "embed.weight":
            return "adapter_embed"
        if tail.endswith(".bias") or ("proj" in tail) or re.search(r"(^|\.)mlp\.\d+\.weight$", tail):
            return "adapter_linear"
        if tail.endswith(".weight") and ("norm" in tail):
            return "adapter_norm_weight"
        return "other"
    m = re.search(r"(?:^|\.)blocks\.\d+\.(.+)$", name)
    if m:
        tail = m.group(1)
        mm = re.match(r"adaln_modulation_(?:self_attn|cross_attn|mlp)\.(\d+)\.weight$", tail)
        if mm:
            return {"1": "adaln_linear_1", "2": "adaln_linear_2"}.get(mm.group(1), "other")
        if re.match(r"(?:self_attn|cross_attn)\.[qk]_norm\.weight$", tail):
            return "qk_norm_weight"
        if re.match(r"(?:self_attn|cross_attn)\.(?:q_proj|k_proj|v_proj|output_proj)\.weight$", tail):
            return "dit_linear_attn"
        if re.match(r"mlp\.layer[12]\.weight$", tail):
            return "dit_linear_mlp"
        return "other"
    if re.search(r"(?:^|\.)final_layer\.", name):
        return "final_layer"
    if re.search(r"(?:^|\.)t_embedding_norm\.weight$", name):
        return "time_embed_norm"
    if re.search(r"(?:^|\.)t_embedder\.", name):
        return "time_embed_linear"
    if re.search(r"(?:^|\.)x_embedder\.", name):
        return "patch_embed"
    return "other"


def tensor_range_stats(w):
    """1 tensor の FP16 変換リスク統計。w は任意 dtype (BF16 可)。戻り: dict (JSON 化可能)。"""
    f = w.detach().to(torch.float32).reshape(-1)
    finite = torch.isfinite(f)
    n_nonfinite = int((~finite).sum())
    a = f.abs()
    af = a[finite]
    nz = af[af > 0]
    h = f.to(torch.float16)
    fin_nz = finite & (f != 0)
    n_cast_inf = int((torch.isinf(h) & finite).sum())
    n_cast_zero = int(((h == 0) & fin_nz).sum())
    n_cast_inexact = int(((h.to(torch.float32) != f) & finite).sum())
    return {
        "numel": int(f.numel()),
        "n_exact_zero": int((f == 0).sum()),
        "n_nonfinite": n_nonfinite,
        "n_gt_fp16max": int((af > FP16_MAX).sum()),
        "n_subnormal": int(((af > 0) & (af < FP16_MIN_NORMAL)).sum()),
        "n_zeroing": int(((af > 0) & (af < FP16_ZEROING)).sum()),
        "n_cast_inf": n_cast_inf,
        "n_cast_zero": n_cast_zero,
        "n_cast_inexact": n_cast_inexact,
        "nz_min_abs": float(nz.min()) if nz.numel() else None,
        "max_abs": float(af.max()) if af.numel() else 0.0,
    }


_COUNT_KEYS = ["numel", "n_exact_zero", "n_nonfinite", "n_gt_fp16max", "n_subnormal", "n_zeroing",
               "n_cast_inf", "n_cast_zero", "n_cast_inexact"]


def merge_stats(acc, st):
    """集計 dict acc に tensor 統計 st を足し込む (件数は加算・nz_min は min・max は max)。acc は空 dict で開始。"""
    acc["n_tensors"] = acc.get("n_tensors", 0) + 1
    for k in _COUNT_KEYS:
        acc[k] = acc.get(k, 0) + st[k]
    if st["nz_min_abs"] is not None:
        cur = acc.get("nz_min_abs")
        acc["nz_min_abs"] = st["nz_min_abs"] if cur is None else min(cur, st["nz_min_abs"])
    else:
        acc.setdefault("nz_min_abs", None)
    acc["max_abs"] = max(acc.get("max_abs", 0.0), st["max_abs"])
    return acc


def risky(st):
    """この tensor に FP16 変換で問題 (inf / 0 化 / サブノーマル / 非有限) が有るか。"""
    return bool(st["n_nonfinite"] or st["n_gt_fp16max"] or st["n_cast_inf"] or st["n_subnormal"]
                or st["n_zeroing"] or st["n_cast_zero"])


def aggregate(rows):
    """行 (各 tensor の {name, category, dtype, shape, **stats}) から種別別・全体の集計を作る。"""
    by_cat = OrderedDict((c, {}) for c in CATEGORIES)
    total = {}
    for r in rows:
        merge_stats(by_cat[r["category"]], r)
        merge_stats(total, r)
    by_cat = OrderedDict((c, v) for c, v in by_cat.items() if v)
    return by_cat, total


def fmt_sci(x):
    return "-" if x is None else f"{x:.4g}"


def make_summary(meta, by_cat, total, dtype_hist, rows, max_list=40):
    """要約 txt の本文。"""
    L = []
    L.append("Anima A2-0 weight range check (BF16 -> FP16)")
    L.append(f"weights : {meta['weights']}")
    L.append(f"tensors : {meta['n_tensors']}  numel={total.get('numel', 0):,}  sec={meta['elapsed_sec']}")
    L.append("on-disk dtype: " + ", ".join(f"{k}={v}" for k, v in dtype_hist.items()))
    L.append("")
    L.append("[全体]")
    for k in ["n_nonfinite", "n_gt_fp16max", "n_cast_inf", "n_subnormal", "n_zeroing", "n_cast_zero",
              "n_cast_inexact", "n_exact_zero"]:
        L.append(f"  {k:<16} {total.get(k, 0):>12,}")
    L.append(f"  nz_min_abs       {fmt_sci(total.get('nz_min_abs'))}   max_abs {fmt_sci(total.get('max_abs'))}")
    L.append("")
    L.append("[種別別]  (inf=n_gt_fp16max  sub=n_subnormal  zero=n_zeroing  inex=n_cast_inexact)")
    hdr = (f"  {'category':<20}{'tensors':>8}{'numel':>14}{'inf':>8}{'sub':>10}{'zero':>10}{'inex':>10}"
           f"{'nz_min':>12}{'max':>12}")
    L.append(hdr)
    for c, v in by_cat.items():
        L.append(f"  {c:<20}{v['n_tensors']:>8}{v['numel']:>14,}{v['n_gt_fp16max']:>8}{v['n_subnormal']:>10}"
                 f"{v['n_zeroing']:>10}{v['n_cast_inexact']:>10}{fmt_sci(v['nz_min_abs']):>12}{fmt_sci(v['max_abs']):>12}")
    bad = [r for r in rows if risky(r)]
    L.append("")
    L.append(f"[要注意 tensor] inf/0化/サブノーマル/非有限のいずれかを持つもの: {len(bad)} 件"
             + (f" (先頭 {max_list} 件)" if len(bad) > max_list else ""))
    for r in bad[:max_list]:
        L.append(f"  {r['name']}  [{r['category']}] inf={r['n_gt_fp16max']} sub={r['n_subnormal']} "
                 f"zero={r['n_zeroing']} nonfinite={r['n_nonfinite']} nz_min={fmt_sci(r['nz_min_abs'])} "
                 f"max={fmt_sci(r['max_abs'])}")
    verdict = ("全 tensor が FP16 正規範囲内 (BF16 -> FP16 は誤差ゼロ)"
               if not bad and total.get("n_cast_inexact", 0) == 0
               else "FP16 範囲外 / 不正確変換あり (上の表を確認)")
    L.append("")
    L.append(f"verdict : {verdict}")
    return "\n".join(L) + "\n"


# ============================================================
# selftest (重み不要)
# ============================================================
def selftest():
    fails = []

    def check(name, cond):
        print(f"[selftest] {'PASS' if cond else 'FAIL'} {name}")
        if not cond:
            fails.append(name)

    cases = {
        "net.blocks.3.adaln_modulation_self_attn.1.weight": "adaln_linear_1",
        "net.blocks.3.adaln_modulation_mlp.2.weight": "adaln_linear_2",
        "net.blocks.0.self_attn.q_norm.weight": "qk_norm_weight",
        "net.blocks.0.cross_attn.k_norm.weight": "qk_norm_weight",
        "net.blocks.0.cross_attn.v_proj.weight": "dit_linear_attn",
        "net.blocks.27.mlp.layer2.weight": "dit_linear_mlp",
        "net.final_layer.adaln_modulation.1.weight": "final_layer",
        "net.final_layer.linear.weight": "final_layer",
        "net.t_embedding_norm.weight": "time_embed_norm",
        "net.t_embedder.1.linear_2.weight": "time_embed_linear",
        "net.x_embedder.proj.1.weight": "patch_embed",
        "net.llm_adapter.embed.weight": "adapter_embed",
        "net.llm_adapter.blocks.0.norm_cross_attn.weight": "adapter_norm_weight",
        "net.llm_adapter.blocks.5.self_attn.q_norm.weight": "adapter_norm_weight",
        "net.llm_adapter.norm.weight": "adapter_norm_weight",
        "net.llm_adapter.blocks.0.cross_attn.o_proj.weight": "adapter_linear",
        "net.llm_adapter.blocks.0.mlp.0.weight": "adapter_linear",
        "net.llm_adapter.blocks.0.mlp.2.bias": "adapter_linear",
        "net.llm_adapter.out_proj.bias": "adapter_linear",
        "blocks.1.self_attn.k_proj.weight": "dit_linear_attn",     # 接頭辞なしでも判定
        "net.something.else": "other",
        "net.blocks.0.unknown.weight": "other",
    }
    for k, want in cases.items():
        got = classify_tensor(k)
        check(f"classify {k} -> {want}", got == want)

    # 範囲外検出
    w = torch.tensor([0.0, 1.0, -2.0, 3e-5, 1e-8, 70000.0, -1e30, 6.2e-5], dtype=torch.float32)
    st = tensor_range_stats(w)
    check("numel/exact_zero", st["numel"] == 8 and st["n_exact_zero"] == 1)
    check("n_gt_fp16max (70000, -1e30)", st["n_gt_fp16max"] == 2)
    check("n_cast_inf (70000, -1e30)", st["n_cast_inf"] == 2)
    check("n_subnormal (3e-5, 1e-8)", st["n_subnormal"] == 2)
    check("n_zeroing (1e-8 のみ)", st["n_zeroing"] == 1)
    check("n_cast_zero (1e-8)", st["n_cast_zero"] == 1)
    check("nz_min_abs = 1e-8", abs(st["nz_min_abs"] - 1e-8) < 1e-12)
    check("max_abs = 1e30", abs(st["max_abs"] - 1e30) / 1e30 < 1e-6)
    check("n_nonfinite = 0", st["n_nonfinite"] == 0)
    check("risky", risky(st))

    # 65504 ちょうどは inf ではない (> 判定)・65519 は RNE で 65504・65520 は inf
    e = tensor_range_stats(torch.tensor([65504.0, 65519.0, 65520.0]))
    check("65504 は gt_fp16max に入らない", e["n_gt_fp16max"] == 2)
    check("RNE: 65520 だけ cast_inf", e["n_cast_inf"] == 1)

    # BF16 起源で正規範囲内なら変換は誤差ゼロ
    g = torch.Generator().manual_seed(0)
    b = torch.randn(4096, generator=g) * 0.02
    b = torch.where(b.abs() < 1e-3, torch.full_like(b, 1e-3), b).to(torch.bfloat16)   # 正規範囲に限定
    sb = tensor_range_stats(b)
    check("BF16 正規範囲内は cast_inexact=0", sb["n_cast_inexact"] == 0 and not risky(sb))
    # BF16 のサブノーマル域 (1e-6 は BF16 で表現可・FP16 では丸め誤差あり) は不正確として検出
    sub = tensor_range_stats(torch.tensor([1e-6], dtype=torch.float32).to(torch.bfloat16))
    check("BF16 のサブノーマル値は cast_inexact>0 かつ n_subnormal=1", sub["n_cast_inexact"] == 1 and sub["n_subnormal"] == 1)

    nf = tensor_range_stats(torch.tensor([1.0, float("nan"), float("inf")]))
    check("非有限を数える", nf["n_nonfinite"] == 2 and nf["n_gt_fp16max"] == 0)
    zs = tensor_range_stats(torch.zeros(4))
    check("全零: nz_min=None・max=0", zs["nz_min_abs"] is None and zs["max_abs"] == 0.0 and not risky(zs))

    # 集計
    rows = [dict(name="a", category="adaln_linear_1", dtype="BF16", shape=[1], **st),
            dict(name="b", category="adaln_linear_1", dtype="BF16", shape=[1], **sb),
            dict(name="c", category="qk_norm_weight", dtype="BF16", shape=[1], **zs)]
    by_cat, total = aggregate(rows)
    check("aggregate: 種別数 (空種別は出さない)", list(by_cat) == ["adaln_linear_1", "qk_norm_weight"])
    check("aggregate: 件数加算", by_cat["adaln_linear_1"]["n_gt_fp16max"] == 2 and total["n_tensors"] == 3)
    check("aggregate: nz_min は最小・max は最大",
          abs(by_cat["adaln_linear_1"]["nz_min_abs"] - 1e-8) < 1e-12 and by_cat["adaln_linear_1"]["max_abs"] >= 1e30 * 0.999)
    check("aggregate: 全零種別の nz_min は None", by_cat["qk_norm_weight"]["nz_min_abs"] is None)
    txt = make_summary({"weights": "x", "n_tensors": 3, "elapsed_sec": 0.0}, by_cat, total,
                       {"BF16": 3}, rows)
    check("summary に種別名と verdict", "adaln_linear_1" in txt and "verdict" in txt and "要注意 tensor" in txt)

    print("[selftest] ALL PASS" if not fails else f"[selftest] {len(fails)} FAIL: {fails}")
    return not fails


# ============================================================
# 実走
# ============================================================
def run_check(weights, out_dir, limit=None):
    from safetensors import safe_open
    header = read_safetensors_header(weights)
    dtype_hist = OrderedDict()
    for v in header.values():
        dtype_hist[v["dtype"]] = dtype_hist.get(v["dtype"], 0) + 1
    names = list(header.keys())
    if limit:
        names = names[:limit]
    rows = []
    t0 = time.time()
    with safe_open(weights, framework="pt", device="cpu") as f:
        for i, name in enumerate(names):
            w = f.get_tensor(name)
            st = tensor_range_stats(w)
            row = OrderedDict(name=name, category=classify_tensor(name), dtype=header[name]["dtype"],
                              shape=header[name]["shape"])
            row.update(st)
            rows.append(row)
            if (i + 1) % 100 == 0 or (i + 1) == len(names):
                print(f"[range] {i + 1}/{len(names)} ({time.time() - t0:.1f}s)")
            del w
    by_cat, total = aggregate(rows)
    meta = {"weights": os.path.abspath(weights), "n_tensors": len(rows),
            "elapsed_sec": round(time.time() - t0, 1), "torch": torch.__version__,
            "thresholds": {"fp16_max": FP16_MAX, "fp16_min_normal": FP16_MIN_NORMAL, "zeroing": FP16_ZEROING},
            "file_bytes": os.path.getsize(weights)}
    os.makedirs(out_dir, exist_ok=True)
    jp = os.path.join(out_dir, "anima_weight_range.json")
    with open(jp, "w", encoding="utf-8") as fo:
        json.dump({"meta": meta, "on_disk_dtype": dtype_hist, "total": total, "by_category": by_cat,
                   "tensors": rows}, fo, ensure_ascii=False, indent=1)
    tp = os.path.join(out_dir, "anima_weight_range_summary.txt")
    txt = make_summary(meta, by_cat, total, dtype_hist, rows)
    with open(tp, "w", encoding="utf-8") as fo:
        fo.write(txt)
    print(txt)
    print(f"[range] json   : {jp}")
    print(f"[range] summary: {tp}")
    return total


def main():
    ap = argparse.ArgumentParser(description="Anima A2-0 重みレンジ検査 (BF16->FP16・CPU のみ)")
    ap.add_argument("--selftest", action="store_true", help="重み不要の純関数テスト")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS, help="DiT + llm_adapter の safetensors")
    ap.add_argument("--out-dir", dest="out_dir", default=None, help="出力先 (作業ツリー外を推奨)")
    ap.add_argument("--limit", type=int, default=None, help="先頭 N tensor のみ (動作確認用)")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.out_dir:
        ap.error("--out-dir が必要 (--selftest を除く)")
    if not os.path.exists(args.weights):
        ap.error(f"重みが無い: {args.weights}")
    run_check(args.weights, args.out_dir, args.limit)


if __name__ == "__main__":
    main()
