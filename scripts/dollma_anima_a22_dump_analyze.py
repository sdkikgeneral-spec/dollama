# -*- coding: utf-8 -*-
"""Anima A2-2 診断段 S3 の生ダンプをオフラインで解析する (事前登録 2 の (2)・判定語なし・数値のみ)。

事前登録: docs/logs/anima-a2/a22/diag/preregistration.md 「事前登録 2」(2) (a)〜(d)。
  (a) r>4 要素は |y_sim| / 行 RMS が tiny (≲1e-2) で、ペアの相方も tiny か
  (b) |Δ| は要素の大きさに依らず行 (token×head) ごとにほぼ一定か・行ごとに双峰か
  (c) h/w 軸の r>4 は |sin θ| が小さい要素に集中するか
  (d) h≠w の非対称は d (チャネル) で説明されるか
本スクリプトは上記を照合するための数値だけを出す (照合は人が行う)。

入力:
  --dump-dir  test_anima_block_parity の DOLLAMA_A22_DUMP_DIR (index.json + little-endian 生 .bin)。
              使うのは b{N}_{cond|uncond}_attn1_{q|k}_roped_cpp (FP16 bits・[H,S,Dh])。
              同じ名前の変種 (_a_lib 等) は C++ と bit 一致かだけ記録する。
  --slim      cond の slim ディレクトリ (manifest.json + block{N}.safetensors)。
  --slim-u    uncond の slim ディレクトリ。
              模擬 sim_scheme_{f32out|f16out}_attn1_{q|k}_roped ([1,H,S,Dh] FP32) を読む (test_anima_block_parity.cpp の load_block と同じ)。
  --golden    golden safetensors (anima_io.safetensors)。dit_rope_cos_f32 / dit_rope_sin_f32 を [S,128] に揃えて読む
              (test_anima_rope.cpp の test_golden と同じキー)。省略時は slim block の同名テンソル (test_anima_block_parity.cpp の load_block)。

r の定義は src/tests/anima_parity_common.hpp と一致させる:
  ulp16          (|x|<2^-14 は 2^-24・非有限は inf・それ以外 2^(floor(log2|x|)-10))
  rope_pair_norm (模擬のペア d <-> d+64 の sqrt(a^2+b^2)・double)
  r_ratio        (|Δ| / (sqrt(2)*ulp16(pair_norm) + ulp16(y_sim)))
  r_element      (どちらかが非有限なら、同じ非有限で 0・それ以外 inf)
  軸区間          kRopeHalf / kRopeEndT / kRopeEndH と rope_axis_of_d (d%64: t [0,22) / h [22,43) / w [43,64))
slim manifest の照合は同 hpp の load_slim_manifest と同じ規則 (status=VALID・smoke/partial 拒否・capture_phase 照合)。
--golden 指定時、slim block にも RoPE 表があれば bit 一致を確かめ、不一致なら警告して slim 側 (kernel が使った表) を採る。

実行例 (研究機):
  py -3.12 scripts/dollma_anima_a22_dump_analyze.py --dump-dir E:/Develop/dollama-runs/anima-a2/a22/diag/dump
      --slim <SLIM> --slim-u <SLIM_U> --golden <GOLDEN> --out-json a22_dump_analyze.json --out-txt a22_dump_analyze.txt
"""
import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys

import numpy as np

SCHEMA = "anima_a22_dump_analyze_v1"

# 軸区間 (anima_parity_common.hpp の kRopeHalf / kRopeEndT / kRopeEndH)
ROPE_HALF = 64
ROPE_END_T = 22
ROPE_END_H = 43
DH = 128

AXIS_NAMES = ("t", "h", "w")
SCHEMES = ("f32out", "f16out")  # test_anima_block_parity.cpp の kSchemes の順
VARIANTS = ("a_lib", "b_default", "c_noreduced", "d_f32out_rne")
# 分位点
QS = (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)
# |sin θ| の bin (事前登録 (c) の例のまま・最後の bin は 1 を含む)
SIN_EDGES = (0.0, 0.1, 0.3, 0.7, 1.0)
# |y_sim| / 行 RMS の bin (log10 区切り)
REL_EDGES = (0.0, 1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0, math.inf)
# |y_sim| 絶対値の bin
ABS_EDGES = (0.0, 2.0 ** -14, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, math.inf)
# 行 max|Δ| 等のヒストグラム (log2 bin・0 は別枠)
LOG2_LO, LOG2_HI = -30, 12
TINY_REL = 1e-2  # 事前登録 (a) の tiny 目安

DUMP_RE = re.compile(r"^b(\d+)_(cond|uncond)_attn1_([qk])_roped_cpp$")


# ----------------------------------------------------------------
# r の定義 (anima_parity_common.hpp と一致)
# ----------------------------------------------------------------
def ulp16(x):
    """FP16 の 1 ulp (anima_parity_common.hpp の ulp16)。x は配列可・float64 を返す。"""
    a = np.abs(np.asarray(x, dtype=np.float64))
    _, e = np.frexp(a)  # a = m * 2^e (m in [0.5,1)) -> floor(log2 a) = e - 1
    out = np.ldexp(1.0, (e - 1 - 10).astype(np.int32)).astype(np.float64)
    out = np.where(a < 2.0 ** -14, 2.0 ** -24, out)
    out = np.where(np.isfinite(a), out, np.inf)
    return out


def rope_pair_norm(a, b):
    """anima_parity_common.hpp の rope_pair_norm (double で計算)。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.sqrt(a * a + b * b)


def r_ratio(abs_diff, pair_norm, y_sim):
    """anima_parity_common.hpp の r_ratio。"""
    return np.asarray(abs_diff, dtype=np.float64) / (math.sqrt(2.0) * ulp16(pair_norm) + ulp16(y_sim))


def r_elements(cpp_f16, sim_f32, pair_norm):
    """anima_parity_common.hpp の r_element の配列版。cpp_f16 は float16 配列 (bits を view したもの)、sim_f32 は float32 配列。"""
    c = np.asarray(cpp_f16).astype(np.float32).astype(np.float64)
    s = np.asarray(sim_f32, dtype=np.float32).astype(np.float64)
    fin = np.isfinite(c) & np.isfinite(s)
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.where(fin, np.abs(c - s), 0.0)
        r = np.where(fin, r_ratio(diff, np.where(fin, pair_norm, 0.0), np.where(fin, s, 0.0)), 0.0)
    same_nonfin = (np.isnan(c) & np.isnan(s)) | (c == s)
    r = np.where(fin, r, np.where(same_nonfin, 0.0, np.inf))
    return r, diff, fin


def axis_of_d(d):
    """anima_parity_common.hpp の rope_axis_of_d (0=t / 1=h / 2=w)。d は配列可。"""
    dd = np.asarray(d) % ROPE_HALF
    return np.where(dd < ROPE_END_T, 0, np.where(dd < ROPE_END_H, 1, 2))


# ----------------------------------------------------------------
# 入力の読み取り
# ----------------------------------------------------------------
def load_dump_index(dump_dir):
    """index.json を読み {name: entry} と、(block, phase, qk) -> name の表を返す。整合しない entry は例外。"""
    path = os.path.join(dump_dir, "index.json")
    with open(path, "r", encoding="utf-8") as f:
        j = json.load(f)
    if j.get("byte_order", "little") != "little":
        raise ValueError(f"byte_order が little でない: {j.get('byte_order')}")
    entries = {}
    for e in j.get("entries", []):
        dt = np.dtype(e["dtype"])
        n = int(np.prod(e["shape"], dtype=np.int64))
        if int(e["bytes"]) != n * dt.itemsize:
            raise ValueError(f"bytes が shape x dtype と合わない: {e['name']}")
        if e["name"] in entries:
            raise ValueError(f"name が重複: {e['name']}")
        entries[e["name"]] = e
    targets = {}
    for name in entries:
        m = DUMP_RE.match(name)
        if m:
            targets[(int(m.group(1)), m.group(2), m.group(3))] = name
    return {"schema": j.get("schema"), "entries": entries, "targets": targets}


def read_dump(dump_dir, entry, verify_sha=True):
    """index の entry から .bin を読み (little-endian)・shape に揃えて返す。sha256 があれば照合する。"""
    path = os.path.join(dump_dir, entry["file"])
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) != int(entry["bytes"]):
        raise ValueError(f"ファイル長が index と違う: {path} ({len(raw)} != {entry['bytes']})")
    if verify_sha and entry.get("sha256"):
        h = hashlib.sha256(raw).hexdigest()
        if h != entry["sha256"]:
            raise ValueError(f"sha256 不一致: {path}")
    dt = np.dtype(entry["dtype"]).newbyteorder("<")
    return np.frombuffer(raw, dtype=dt).reshape(entry["shape"])


class _MiniSafeOpen:
    """safetensors が import できない環境向けの最小読み取り (8 byte ヘッダ長 + JSON + 生データ・little-endian)。"""

    _DT = {"F32": "<f4", "F16": "<f2", "F64": "<f8", "BF16": None, "I64": "<i8", "I32": "<i4"}

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(n).decode("utf-8"))
        self.base = 8 + n

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def keys(self):
        return [k for k in self.header if k != "__metadata__"]

    def get_tensor(self, name):
        h = self.header[name]
        dt = self._DT.get(h["dtype"])
        if dt is None:
            raise ValueError(f"未対応 dtype: {h['dtype']}")
        b0, b1 = h["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + b0)
            raw = f.read(b1 - b0)
        return np.frombuffer(raw, dtype=dt).reshape(h["shape"])


def safe_open_np(path):
    """safetensors.numpy の safe_open (無ければ最小読み取り)。"""
    try:
        from safetensors import safe_open
        return safe_open(path, framework="np")
    except ImportError:
        return _MiniSafeOpen(path)


def load_slim_manifest(slim_dir, expect_phase):
    """manifest.json の files.block{N} -> {file, tensors}。
    照合は anima_parity_common.hpp の load_slim_manifest と同じ規則: status は VALID のみ (INVALID* も拒否)・
    smoke / partial は拒否・capture_phase は expect_phase と一致 (欠落は cond のときだけ許容)。"""
    path = os.path.join(slim_dir, "manifest.json")
    with open(path, "r", encoding="utf-8") as f:
        j = json.load(f)
    st = j.get("status", "")
    if st.startswith("INVALID"):
        raise ValueError(f"slim manifest が {st}: {path}")
    if st != "VALID":
        raise ValueError(f"slim manifest の status が VALID でない ('{st}'): {path}")
    if j.get("smoke", False) or j.get("partial", False):
        raise ValueError(f"slim manifest が smoke / partial 由来: {path}")
    cp = j.get("capture_phase") or ""
    if not cp:
        if expect_phase != "cond":
            raise ValueError(f"slim manifest に capture_phase が無い ({expect_phase} には必須): {path}")
    elif cp != expect_phase:
        raise ValueError(f"slim manifest の capture_phase='{cp}' が期待 '{expect_phase}' と違う: {path}")
    if not isinstance(j.get("files"), dict):
        raise ValueError(f"slim manifest に files が無い: {path}")
    out = {}
    for k, v in (j.get("files") or {}).items():
        if k.startswith("block"):
            out[int(k[5:])] = v
    return out


def _sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_sim_roped(slim_dir, manifest, block, qk, H, S):
    """sim_scheme_{f32out,f16out}_attn1_{q|k}_roped を [H,S,Dh] float32 で返す ({scheme: arr})。manifest に sha があれば照合。"""
    ent = manifest[block]
    path = os.path.join(slim_dir, ent["file"])
    out = {}
    with safe_open_np(path) as f:
        for sc in SCHEMES:
            nm = f"sim_scheme_{sc}_attn1_{qk}_roped"
            a = np.asarray(f.get_tensor(nm))
            exp = (ent.get("tensors") or {}).get(nm, {}).get("sha256")
            if not exp:
                raise ValueError(f"manifest に sha256 が無い: {nm} ({path})")
            if _sha_arr(a) != exp:
                raise ValueError(f"slim テンソルが manifest の sha256 と不一致: {nm} ({path})")
            if a.size != H * S * DH:
                raise ValueError(f"{nm} の要素数 {a.size} != H*S*Dh {H * S * DH}")
            out[sc] = np.ascontiguousarray(a, dtype=np.float32).reshape(H, S, DH)
    return out


def load_rope_table(path, S):
    """dit_rope_cos_f32 / dit_rope_sin_f32 を [S,128] float32 で返す。"""
    with safe_open_np(path) as f:
        keys = set(f.keys())
        for k in ("dit_rope_cos_f32", "dit_rope_sin_f32"):
            if k not in keys:
                raise KeyError(f"{k} が無い: {path}")
        c = np.asarray(f.get_tensor("dit_rope_cos_f32"), dtype=np.float32).reshape(-1, DH)
        s = np.asarray(f.get_tensor("dit_rope_sin_f32"), dtype=np.float32).reshape(-1, DH)
    if c.shape[0] != S or s.shape[0] != S:
        raise ValueError(f"RoPE 表の行数 {c.shape[0]} != S {S}: {path}")
    return c, s


# ----------------------------------------------------------------
# 集計の小道具
# ----------------------------------------------------------------
def quantiles(x):
    """分位点 (QS) と n・max。空なら n=0 のみ。非有限は除いて数え、件数を別に出す。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    fin = np.isfinite(x)
    out = {"n": int(x.size), "n_nonfinite": int((~fin).sum())}
    x = x[fin]
    if x.size == 0:
        return out
    qv = np.quantile(x, QS)
    out["q"] = {f"{q:g}": float(v) for q, v in zip(QS, qv)}
    out["max"] = float(x.max())
    out["mean"] = float(x.mean())
    return out


def bin_counts(values, edges, masks):
    """values を edges で区切り (最後の bin は右端を含む)、bin ごとに {n, <mask名>: 件数} を返す。"""
    v = np.asarray(values, dtype=np.float64).ravel()
    idx = np.searchsorted(np.asarray(edges[1:-1], dtype=np.float64), v, side="right")
    nb = len(edges) - 1
    rows = []
    total = v.size
    for b in range(nb):
        sel = idx == b
        row = {"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(sel.sum())}
        row["elem_frac"] = row["n"] / total if total else 0.0
        for k, m in masks.items():
            mm = np.asarray(m).ravel()
            row[k] = int((sel & mm).sum())
        rows.append(row)
    for k, m in masks.items():
        tot = int(np.asarray(m).sum())
        for row in rows:
            row[k + "_frac"] = row[k] / tot if tot else 0.0
    return rows


def log2_hist(x):
    """x >= 0 の log2 ヒストグラム。0 は zero 枠・bin k は [2^k, 2^(k+1))。範囲外は端に寄せる。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    fin = np.isfinite(x)
    zero = int(((x == 0) & fin).sum())
    pos = x[fin & (x > 0)]
    k = np.clip(np.floor(np.log2(pos)).astype(np.int64), LOG2_LO, LOG2_HI)
    vals, cnts = np.unique(k, return_counts=True)
    return {"zero": zero, "nonfinite": int((~fin).sum()),
            "bins": {str(int(v)): int(c) for v, c in zip(vals, cnts)}}


def bimodality_coefficient(x):
    """Sarle の双峰係数 BC = (g^2+1) / (k_ex + 3(n-1)^2/((n-2)(n-3)))。一様分布で 5/9 ≈ 0.555 (目安値・判定には使わない)。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    n = x.size
    if n < 4:
        return None
    m = x.mean()
    d = x - m
    m2 = (d * d).mean()
    if m2 == 0:
        return None
    g = (d ** 3).mean() / m2 ** 1.5
    k = (d ** 4).mean() / m2 ** 2 - 3.0
    return float((g * g + 1.0) / (k + 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def binned_stat(key_values, edges, diff, extra=None):
    """key_values を edges で区切り、bin ごとの |Δ| の中央値・平均・p90 (と extra の中央値) を返す。"""
    kv = np.asarray(key_values, dtype=np.float64).ravel()
    df = np.asarray(diff, dtype=np.float64).ravel()
    idx = np.searchsorted(np.asarray(edges[1:-1], dtype=np.float64), kv, side="right")
    rows = []
    for b in range(len(edges) - 1):
        sel = (idx == b) & np.isfinite(kv)
        row = {"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(sel.sum())}
        if row["n"]:
            v = df[sel]
            row["absdiff_median"] = float(np.median(v))
            row["absdiff_mean"] = float(v.mean())
            row["absdiff_p90"] = float(np.quantile(v, 0.9))
            row["absdiff_max"] = float(v.max())
            row["frac_nonzero"] = float((v > 0).mean())
            for name, arr in (extra or {}).items():
                ev = np.asarray(arr, dtype=np.float64).ravel()[sel]
                ev = ev[np.isfinite(ev)]
                row[name + "_median"] = float(np.median(ev)) if ev.size else None
        rows.append(row)
    return rows


# ----------------------------------------------------------------
# 1 テンソル (block, phase, q|k, scheme) の解析
# ----------------------------------------------------------------
def analyze_tensor(cpp_f16, sim, rcos, rsin, max_list=200):
    """cpp_f16: [H,S,128] float16 / sim: [H,S,128] float32 / rcos, rsin: [S,128] float32。数値だけの dict を返す。"""
    H, S, D = sim.shape
    if D != DH or cpp_f16.shape != sim.shape:
        raise ValueError(f"shape 不一致: cpp {cpp_f16.shape} sim {sim.shape}")
    s64 = sim.astype(np.float64)
    # ペアの相方 (d <-> d+64) の模擬値
    partner = np.concatenate([s64[..., ROPE_HALF:], s64[..., :ROPE_HALF]], axis=-1)
    pn = rope_pair_norm(s64, partner)
    r, diff, fin = r_elements(cpp_f16, sim, pn)

    # 行 RMS (head, token の 128 次元・模擬値)
    rms = np.sqrt(np.mean(s64 * s64, axis=-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(s64) / rms[..., None]
        rel_partner = np.abs(partner) / rms[..., None]
    absy = np.abs(s64)

    d_idx = np.arange(D)
    axis = axis_of_d(d_idx)  # [128]
    axis_full = np.broadcast_to(axis, r.shape)
    abs_sin = np.abs(rsin.astype(np.float64))  # [S,128]
    abs_sin_full = np.broadcast_to(abs_sin[None, :, :], r.shape)

    g1 = r > 1.0
    g4 = r > 4.0
    res = {
        "H": H, "S": S, "Dh": D,
        "n": int(r.size), "n_nonfinite_pair": int((~fin).sum()),
        "n_gt1": int(g1.sum()), "n_gt4": int(g4.sum()),
        "max_r": float(r.max()) if r.size else 0.0,
        "rows_zero_rms": int((rms == 0).sum()),
    }

    # ---- (a) r>4 / r>1 の自身・相方の |y_sim| / 行 RMS ----
    pa = {}
    for nm, m in (("gt4", g4), ("gt1", g1)):
        sv = rel[m]
        pv = rel_partner[m]
        ent = {"self_rel": quantiles(sv), "partner_rel": quantiles(pv)}
        if sv.size:
            ent["frac_self_le_tiny"] = float((sv <= TINY_REL).mean())
            ent["frac_partner_le_tiny"] = float((pv <= TINY_REL).mean())
            ent["frac_both_le_tiny"] = float(((sv <= TINY_REL) & (pv <= TINY_REL)).mean())
            ent["all_self_le_tiny"] = bool((sv <= TINY_REL).all())
            ent["all_both_le_tiny"] = bool(((sv <= TINY_REL) & (pv <= TINY_REL)).all())
            ent["count_self_gt_tiny"] = int((sv > TINY_REL).sum())
            ent["count_partner_gt_tiny"] = int((pv > TINY_REL).sum())
        pa[nm] = ent
    pa["tiny_threshold"] = TINY_REL
    # 全要素の自身 rel の分布 (比較の基準)
    pa["all_self_rel"] = quantiles(rel)
    res["pred_a"] = pa

    # r>4 要素の明細 (r 降順・上限 max_list)
    hh, ss, dd = np.nonzero(g4)
    order = np.argsort(-r[hh, ss, dd], kind="stable")[:max_list]
    lst = []
    cpp64 = np.asarray(cpp_f16).astype(np.float64)
    for i in order:
        h_, s_, d_ = int(hh[i]), int(ss[i]), int(dd[i])
        lst.append({"h": h_, "s": s_, "d": d_, "axis": AXIS_NAMES[int(axis[d_])],
                    "y_cpp": float(cpp64[h_, s_, d_]), "y_sim": float(s64[h_, s_, d_]),
                    "pair_norm": float(pn[h_, s_, d_]), "absdiff": float(diff[h_, s_, d_]), "r": float(r[h_, s_, d_]),
                    "rel": float(rel[h_, s_, d_]), "partner_rel": float(rel_partner[h_, s_, d_]),
                    "abs_sin": float(abs_sin[s_, d_]), "row_rms": float(rms[h_, s_])})
    res["gt4_elements"] = {"listed": len(lst), "total": int(g4.sum()), "items": lst}

    # ---- (b) 行ごとの |Δ| ----
    row_med = np.median(diff, axis=-1)  # [H,S]
    row_max = diff.max(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        row_max_over_rms = row_max / rms
        row_max_over_med = np.where(row_med > 0, row_max / row_med, np.nan)
    row_has_g4 = g4.any(axis=-1)
    row_has_g1 = g1.any(axis=-1)
    pb = {
        "rows": int(row_max.size),
        "row_median_absdiff": quantiles(row_med),
        "row_max_absdiff": quantiles(row_max),
        "row_max_over_rms": quantiles(row_max_over_rms),
        "row_max_over_row_median": quantiles(row_max_over_med),
        "rows_median_zero": int((row_med == 0).sum()),
        "hist_log2_row_max_absdiff": log2_hist(row_max),
        "hist_log2_row_median_absdiff": log2_hist(row_med),
        "bimodality_coef_log2_row_max": bimodality_coefficient(np.log2(row_max[row_max > 0])),
        "bimodality_coef_log2_row_median": bimodality_coefficient(np.log2(row_med[row_med > 0])),
    }
    # r>4 / r>1 を含む行が「|Δ| の大きい行」に偏るか: 行 max|Δ| の順位 (0=最小・1=最大)
    flat = row_max.ravel()
    rank = np.empty(flat.size, dtype=np.float64)
    rank[np.argsort(flat, kind="stable")] = np.arange(flat.size) / max(1, flat.size - 1)
    q90 = np.quantile(flat, 0.9)
    q99 = np.quantile(flat, 0.99)
    for nm, m in (("gt4", row_has_g4.ravel()), ("gt1", row_has_g1.ravel())):
        ent = {"rows_with": int(m.sum())}
        if m.any():
            ent["row_max_rank"] = quantiles(rank[m])
            ent["frac_in_top10pct_row_max"] = float((flat[m] >= q90).mean())
            ent["frac_in_top1pct_row_max"] = float((flat[m] >= q99).mean())
            ent["hist_log2_row_max_absdiff"] = log2_hist(flat[m])
        pb["rows_" + nm] = ent
    res["pred_b"] = pb

    # 要素の大きさと |Δ|: |y_sim|/行 RMS の bin・|y_sim| 絶対値の bin
    ulp_units = diff / ulp16(s64)
    with np.errstate(divide="ignore", invalid="ignore"):
        diff_over_row_med = np.where(row_med[..., None] > 0, diff / row_med[..., None], np.nan)
        diff_over_rms = diff / rms[..., None]
    extra = {"absdiff_ulp16": ulp_units, "absdiff_over_row_median": diff_over_row_med, "absdiff_over_row_rms": diff_over_rms}
    res["size_vs_absdiff"] = {
        "by_rel": binned_stat(rel, REL_EDGES, diff, extra),
        "by_abs": binned_stat(absy, ABS_EDGES, diff, extra),
    }
    nz = (diff > 0) & np.isfinite(rel) & (absy > 0)
    if nz.sum() > 2:
        res["size_vs_absdiff"]["pearson_log2_absy_log2_absdiff_nonzero"] = float(
            np.corrcoef(np.log2(absy[nz]), np.log2(diff[nz]))[0, 1])
        res["size_vs_absdiff"]["pearson_log2_rel_log2_absdiff_over_rms_nonzero"] = float(
            np.corrcoef(np.log2(rel[nz]), np.log2(diff_over_rms[nz]))[0, 1])

    # ---- (c) 軸別 × |sin θ| bin ----
    pc = {}
    for ai, an in enumerate(AXIS_NAMES):
        sel = axis_full == ai
        pc[an] = bin_counts(abs_sin_full[sel], SIN_EDGES, {"g1": g1[sel], "g4": g4[sel]})
    hw = axis_full != 0
    pc["hw"] = bin_counts(abs_sin_full[hw], SIN_EDGES, {"g1": g1[hw], "g4": g4[hw]})
    # t 軸の表が恒等 (cos=1・sin=0) でない要素数 (表上・[S,128] のうち t 列)
    tcols = axis == 0
    pc["t_axis_table_nonidentity"] = int(((rcos[:, tcols] != 1.0) | (rsin[:, tcols] != 0.0)).sum())
    res["pred_c"] = pc

    # ---- (d) d (ペア 0..63) ごとの件数・h/w 比較 ----
    g1_d = g1.sum(axis=(0, 1))
    g4_d = g4.sum(axis=(0, 1))
    per_pair = []
    for p in range(ROPE_HALF):
        per_pair.append({"pair": p, "axis": AXIS_NAMES[int(axis[p])],
                         "g1_lo": int(g1_d[p]), "g1_hi": int(g1_d[p + ROPE_HALF]),
                         "g4_lo": int(g4_d[p]), "g4_hi": int(g4_d[p + ROPE_HALF]),
                         "g1": int(g1_d[p] + g1_d[p + ROPE_HALF]), "g4": int(g4_d[p] + g4_d[p + ROPE_HALF])})
    tot = {an: {"g1": 0, "g4": 0, "n": 0} for an in AXIS_NAMES}
    for e in per_pair:
        t = tot[e["axis"]]
        t["g1"] += e["g1"]
        t["g4"] += e["g4"]
        t["n"] += 2 * H * S
    # h と w は同じ周波数並び (dim_h = dim_w = 42) なので、軸内添字 i で並べる
    nh = ROPE_END_H - ROPE_END_T
    nw = ROPE_HALF - ROPE_END_H
    hw_local = []
    for i in range(max(nh, nw)):
        row = {"i": i}
        if i < nh:
            e = per_pair[ROPE_END_T + i]
            row.update({"h_pair": e["pair"], "h_g1": e["g1"], "h_g4": e["g4"]})
        if i < nw:
            e = per_pair[ROPE_END_H + i]
            row.update({"w_pair": e["pair"], "w_g1": e["g1"], "w_g4": e["g4"]})
        hw_local.append(row)
    res["pred_d"] = {"per_pair": per_pair, "axis_totals": tot, "hw_by_local_index": hw_local}
    return res


# ----------------------------------------------------------------
# 要約テキスト
# ----------------------------------------------------------------
def _f(x):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    return f"{x:.3e}"


def _qline(q):
    if not q or "q" not in q:
        return f"n={q.get('n', 0) if q else 0}"
    qq = q["q"]
    return (f"n={q['n']} min={_f(qq['0'])} p10={_f(qq['0.1'])} p50={_f(qq['0.5'])} p90={_f(qq['0.9'])} "
            f"p99={_f(qq['0.99'])} max={_f(q['max'])}")


def summarize(key, res):
    L = [f"=== {key} ===",
         f"n={res['n']} n_gt1={res['n_gt1']} n_gt4={res['n_gt4']} max_r={_f(res['max_r'])} nonfinite_pair={res['n_nonfinite_pair']} "
         f"rows_zero_rms={res['rows_zero_rms']}"]
    pa = res["pred_a"]
    L.append(f"(a) 全要素 |y_sim|/rowRMS: {_qline(pa['all_self_rel'])}")
    for nm in ("gt4", "gt1"):
        e = pa[nm]
        L.append(f"(a) r>{nm[2:]} self    |y_sim|/rowRMS: {_qline(e['self_rel'])}")
        L.append(f"(a) r>{nm[2:]} partner |y_sim|/rowRMS: {_qline(e['partner_rel'])}")
        if "frac_self_le_tiny" in e:
            L.append(f"(a) r>{nm[2:]} <= {pa['tiny_threshold']:g}: self {e['frac_self_le_tiny']:.4f} partner {e['frac_partner_le_tiny']:.4f} "
                     f"both {e['frac_both_le_tiny']:.4f} (all_self={e['all_self_le_tiny']} all_both={e['all_both_le_tiny']} "
                     f"self>tiny={e['count_self_gt_tiny']} partner>tiny={e['count_partner_gt_tiny']})")
    pb = res["pred_b"]
    L.append(f"(b) 行 median|Δ|: {_qline(pb['row_median_absdiff'])} (median=0 の行 {pb['rows_median_zero']}/{pb['rows']})")
    L.append(f"(b) 行 max|Δ|   : {_qline(pb['row_max_absdiff'])}")
    L.append(f"(b) 行 max/median: {_qline(pb['row_max_over_row_median'])}")
    L.append(f"(b) 双峰係数 log2(行max)={_f(pb['bimodality_coef_log2_row_max'])} log2(行median)={_f(pb['bimodality_coef_log2_row_median'])} (一様=0.555)")
    h = pb["hist_log2_row_max_absdiff"]
    L.append("(b) hist log2(行max|Δ|): zero=" + str(h["zero"]) + " " + " ".join(f"{k}:{v}" for k, v in h["bins"].items()))
    for nm in ("gt4", "gt1"):
        e = pb["rows_" + nm]
        if e["rows_with"]:
            L.append(f"(b) r>{nm[2:]} を含む行 {e['rows_with']}: 行max順位 {_qline(e['row_max_rank'])} "
                     f"top10%={e['frac_in_top10pct_row_max']:.3f} top1%={e['frac_in_top1pct_row_max']:.3f}")
        else:
            L.append(f"(b) r>{nm[2:]} を含む行 0")
    sv = res["size_vs_absdiff"]
    L.append("(b) |y_sim|/rowRMS bin ごとの |Δ| (n / median / p90 / median ulp16 / median Δ÷行median):")
    for row in sv["by_rel"]:
        if row["n"]:
            L.append(f"    [{row['lo']:g},{row['hi']:g}) n={row['n']} med={_f(row['absdiff_median'])} p90={_f(row['absdiff_p90'])} "
                     f"ulp={_f(row['absdiff_ulp16_median'])} /rowmed={_f(row['absdiff_over_row_median_median'])}")
    for k in ("pearson_log2_absy_log2_absdiff_nonzero", "pearson_log2_rel_log2_absdiff_over_rms_nonzero"):
        if k in sv:
            L.append(f"(b) {k}={sv[k]:.4f}")
    pc = res["pred_c"]
    L.append(f"(c) t 軸の表 非恒等数={pc['t_axis_table_nonidentity']}")
    for an in ("t", "h", "w", "hw"):
        cells = " ".join(f"[{r_['lo']:g},{r_['hi']:g}] elem={r_['elem_frac']:.3f} g1={r_['g1']}({r_['g1_frac']:.3f}) g4={r_['g4']}({r_['g4_frac']:.3f})"
                         for r_ in pc[an])
        L.append(f"(c) {an}: {cells}")
    pdd = res["pred_d"]
    L.append("(d) 軸合計: " + " ".join(f"{an} n={v['n']} g1={v['g1']} g4={v['g4']}" for an, v in pdd["axis_totals"].items()))
    L.append("(d) h/w 軸内添字 i: h_g1/w_g1 h_g4/w_g4")
    L.append("    " + " ".join(f"{r_['i']}:{r_.get('h_g1', '-')}/{r_.get('w_g1', '-')},{r_.get('h_g4', '-')}/{r_.get('w_g4', '-')}"
                               for r_ in pdd["hw_by_local_index"]))
    nzp = [e for e in pdd["per_pair"] if e["g1"]]
    L.append("(d) r>1 のある pair (pair:axis g1(lo/hi) g4): " +
             (" ".join(f"{e['pair']}:{e['axis']} {e['g1']}({e['g1_lo']}/{e['g1_hi']}) {e['g4']}" for e in nzp) or "-"))
    g4l = res["gt4_elements"]
    L.append(f"r>4 明細 ({g4l['listed']}/{g4l['total']} 件・r 降順・h s d axis r rel partner_rel |sin| pair_norm):")
    for e in g4l["items"][:50]:
        L.append(f"    h={e['h']} s={e['s']} d={e['d']} {e['axis']} r={e['r']:.2f} rel={e['rel']:.3e} prel={e['partner_rel']:.3e} "
                 f"|sin|={e['abs_sin']:.3f} pn={e['pair_norm']:.3e}")
    return "\n".join(L)


# ----------------------------------------------------------------
# main
# ----------------------------------------------------------------
def run(args):
    idx = load_dump_index(args.dump_dir)
    slims = {"cond": args.slim, "uncond": args.slim_u}
    manifests = {}
    report = {"schema": SCHEMA, "dump_dir": args.dump_dir, "dump_schema": idx["schema"],
              "slim": args.slim, "slim_u": args.slim_u, "golden": args.golden,
              "r_definition": "anima_parity_common.hpp の ulp16 / rope_pair_norm / r_ratio / r_element",
              "axis_ranges_mod64": {"t": [0, ROPE_END_T], "h": [ROPE_END_T, ROPE_END_H], "w": [ROPE_END_H, ROPE_HALF]},
              "results": {}}
    texts = []
    rope_cache = {}
    for (b, ph, qk) in sorted(idx["targets"]):
        if slims.get(ph) is None:
            texts.append(f"[skip] b{b} {ph} {qk}: slim 未指定")
            continue
        if ph not in manifests:
            manifests[ph] = load_slim_manifest(slims[ph], ph)
        name = idx["targets"][(b, ph, qk)]
        ent = idx["entries"][name]
        H, S, D = ent["shape"]
        if D != DH:
            raise ValueError(f"Dh != 128: {name}")
        cpp = read_dump(args.dump_dir, ent, verify_sha=not args.no_verify_sha)
        if cpp.dtype != np.float16:
            raise ValueError(f"cpp が float16 でない: {name}")
        cpp = np.ascontiguousarray(cpp)
        # 変種と C++ の bit 一致 (記録のみ)
        variants = {}
        base = name[: -len("cpp")]
        for v in VARIANTS:
            vn = base + v
            if vn in idx["entries"]:
                ve = idx["entries"][vn]
                if ve.get("sha256") and ent.get("sha256"):
                    variants[v] = ve["sha256"] == ent["sha256"]
                else:
                    variants[v] = bool(np.array_equal(read_dump(args.dump_dir, ve, False).view(np.uint16), cpp.view(np.uint16)))
        # RoPE 表
        slim_tab = None
        try:
            slim_tab = load_rope_table(os.path.join(slims[ph], manifests[ph][b]["file"]), S)
        except KeyError:
            slim_tab = None  # slim block に RoPE 表が無い
        rope_golden_equal_slim = None
        if args.golden:
            if "golden" not in rope_cache:
                rope_cache["golden"] = load_rope_table(args.golden, S)
            gcos, gsin = rope_cache["golden"]
            if slim_tab is not None:
                rope_golden_equal_slim = bool(np.array_equal(gcos.view(np.uint32), slim_tab[0].view(np.uint32)) and
                                              np.array_equal(gsin.view(np.uint32), slim_tab[1].view(np.uint32)))
            if slim_tab is not None and not rope_golden_equal_slim:
                msg = f"[warn] b{b} {ph} {qk}: golden と slim の RoPE 表が bit 不一致 -> slim 側 (kernel が使った表) を採用"
                print(msg, file=sys.stderr, flush=True)
                texts.append(msg)
                rcos, rsin = slim_tab
                rope_src = f"slim:{ph}:block{b} (golden 不一致)"
            else:
                rcos, rsin = gcos, gsin
                rope_src = "golden" + ("" if slim_tab is None else " (slim と bit 一致)")
        else:
            if slim_tab is None:
                raise ValueError(f"--golden 省略時に slim block{b} ({ph}) に RoPE 表が無い")
            rcos, rsin = slim_tab
            rope_src = f"slim:{ph}:block{b}"
        sims = load_sim_roped(slims[ph], manifests[ph], b, qk, H, S)
        same = bool(np.array_equal(sims["f32out"].view(np.uint32), sims["f16out"].view(np.uint32)))
        for sc in (("f32out",) if same else SCHEMES):
            key = f"b{b}_{ph}_{qk}" + ("" if same else f"_sim_{sc}")
            res = analyze_tensor(cpp, sims[sc], rcos, rsin, max_list=args.max_list)
            res.update({"block": b, "phase": ph, "qk": qk, "sim_scheme": sc, "sim_f32out_equals_f16out": same,
                        "dump_name": name, "variants_bit_equal_cpp": variants, "rope_source": rope_src,
                        "rope_golden_equal_slim": rope_golden_equal_slim})
            report["results"][key] = res
            texts.append(summarize(key, res))
            print(f"[a22-dump] {key} n_gt1={res['n_gt1']} n_gt4={res['n_gt4']} max_r={res['max_r']:.3f}", flush=True)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    head = [f"# A2-2 dump オフライン解析 ({SCHEMA}) 判定語なし・数値のみ",
            f"# dump={args.dump_dir} slim={args.slim} slim_u={args.slim_u} golden={args.golden}",
            f"# r = |y_cpp - y_sim| / (sqrt2*ulp16(pair_norm) + ulp16(|y_sim|)) (anima_parity_common.hpp)・rowRMS = 模擬の (head,token) 128 次元",
            ""]
    txt = "\n".join(head) + "\n\n".join(texts) + "\n"
    if args.out_txt:
        with open(args.out_txt, "w", encoding="utf-8") as f:
            f.write(txt)
    return report


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Anima A2-2 診断段ダンプのオフライン解析 (事前登録 2 の (2))")
    ap.add_argument("--dump-dir", required=True, help="index.json と .bin のあるディレクトリ (DOLLAMA_A22_DUMP_DIR)")
    ap.add_argument("--slim", help="cond の slim ディレクトリ (DOLLAMA_ANIMA_SLIM)")
    ap.add_argument("--slim-u", help="uncond の slim ディレクトリ (DOLLAMA_ANIMA_SLIM_U)")
    ap.add_argument("--golden", help="golden safetensors (DOLLAMA_ANIMA_GOLDEN)。省略時は slim block の RoPE 表")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-txt", required=True)
    ap.add_argument("--max-list", type=int, default=200, help="r>4 明細の上限件数 (JSON)")
    ap.add_argument("--no-verify-sha", action="store_true", help="ダンプ .bin の sha256 照合を省く")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.slim is None and args.slim_u is None:
        print("--slim / --slim-u のどちらも無い", file=sys.stderr)
        return 2
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
