# -*- coding: utf-8 -*-
"""Anima A2-P / P1: tf-bf16 物差しの作り直し (golden_a2 のみ読む・重み不要・CPU で動く)。

目的 (docs/anima-plan.md §5.2・A2-P 計画 P1):
  1. 使用した tensor の内容 sha256 manifest (ファイル sha ではなく tensor のバイト列。再ダンプ照合用)。
  2. FP32 キーで `out - in == sum_k gate_k * y_k` (残差の恒等式) を float64 併算で検証 = gate の意味取り違えの検出。
     tfbf16 側の同じ計算の不一致 = bf16 残差丸め量 (参考値・合否なし)。
  3. 枝 (attn1 / attn2 / ff) ごとに y・gate*y (tfbf16 gate / FP32 gate の 2 通り)・Σ・delta の
     rel_l2 / cos / max_abs / max_abs/max|ref| / token 別 rel_l2 の p99・max (rms 比 MAE も)。
     massive token / 非 massive token の分離表を併記。
  4. block25 step0 cond の attn1 logit を q/k_normed + rope からオフライン計算し max/min を出す。
     golden meta の running max (216.7) と一致すれば P6 (step 特定の GPU 走行) は不要。

キー命名 (scripts/dollma_dump_anima_golden.py の register_block_capture / register_tf_bf16 / build_save_dict で確定):
  FP32 run   : dit_b{N}_{in_hidden,out,attn1_out,attn2_out,ff_out,norm{1,2,3}_gate,...}_f32
  tf-bf16    : dit_b{N}_tfbf16_{同上}_f32   (入力を bf16 化した bf16 コピー block 単独の出力を f32 に上げて保存)
  rope       : dit_rope_cos_f32 / dit_rope_sin_f32 (block 共通)
  末尾 _f16 は FP16 変換版 (|x|<=65504 のみ) で本スクリプトは使わない。
  gate の形状: CosmosAdaLayerNormZero は shift/scale/gate を chunk 後 (embedded_timestep.ndim==2 なら) unsqueeze(1) するので
    [B,1,C] の見込み。ただし [B,C] / [B,S,C] でも壊れないよう broadcast 用に整形する (推測の部分・研究機の実形状は出力に記録)。
  block 前処理: 本スクリプトの恒等式は block 先頭の `extra_pos_emb` 加算が無い前提 (anima は extra_pos_embed_type=None・§6)。
    恒等式が崩れたらまず in_hidden の捕捉位置 (pre_arg=0 = 加算前) を疑うこと。

実行 (研究機 CPU・重み不要。numpy + safetensors のみ):
  models/anima/.venv/Scripts/python.exe scripts/dollma_anima_a2_ruler.py --golden <golden_a2.safetensors> --meta <meta_golden_a2.json> --out-dir <dir>
  py -3.12 scripts/dollma_anima_a2_ruler.py --selftest
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

# ---- コード定数 (P1 で凍結。P3 の結果を見て変えない) ----
MASSIVE_FACTOR = 32.0          # FP32 in_hidden の token 行 max|x| > 32 * median_t(行 max|x|) で massive token
IDENT_PASS = 1e-6              # FP32 側恒等式の合格上限 (rel_l2)
IDENT_STOP = 1e-4              # これを超え、かつ FP32 丸めでも説明できないときキー解釈の誤りとして止める
# 補足 (計画からの逸脱・要レビュー): massive token (2.7e5) を含む block では out-in の絶対誤差が fp32 丸め (out の ulp) で
# 決まり、delta が小さいと rel_l2(vs Σ) だけでは 1e-6 を超え得る。そこで要素ごとの ulp 基準
#   ref_i = |in_i| + Σ_k |g_k⊙y_k|_i (float64)・ulp_err = max_i |delta_i - Σ_i| / (2^-24 · max(ref_i, tiny))
# が IDENT_ULP_OK 以下なら「fp32 丸めで説明可 = PASS(ulp)」とする (全体 max|out| 基準だと小さい要素の誤りを隠すため要素ごと)。
IDENT_ULP_OK = 8.0
LOGIT_MATCH_RTOL = 1e-4        # オフライン logit max/min と golden running max/min の一致許容 (相対・非対称判定に使う)
BRANCHES = ("attn1", "attn2", "ff")
GATE_NAME = {"attn1": "norm1", "attn2": "norm2", "ff": "norm3"}   # block 内の対応 (norm1→attn1 / norm2→attn2 / norm3→ff)
HEAD_DIM = 128


# ============================================================
# 純関数 (numpy・float64)
# ============================================================
def rel_l2(a, ref):
    """||a-ref||_2 / ||ref||_2 (float64)。ref が 0 のときは a も 0 なら 0・でなければ inf。"""
    a = np.asarray(a, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    den = float(np.sqrt(np.sum(ref * ref)))
    num = float(np.sqrt(np.sum((a - ref) ** 2)))
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / den


def cos_sim(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(a, b) / (na * nb))


def token_rel_l2(a, ref):
    """[S,C] の token (行) ごとの rel_l2。ref 行が 0 の行は a も 0 なら 0・でなければ inf。"""
    a = np.asarray(a, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    num = np.sqrt(np.sum((a - ref) ** 2, axis=1))
    den = np.sqrt(np.sum(ref * ref, axis=1))
    out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.where(num > 0, np.inf, 0.0))
    return out


def rms_ratio_mae(a, ref):
    """token ごとの rms(a)/rms(ref) - 1 の絶対値の平均 (ref の rms が 0 の token は除く)。"""
    a = np.asarray(a, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    ra = np.sqrt(np.mean(a * a, axis=1))
    rr = np.sqrt(np.mean(ref * ref, axis=1))
    ok = rr > 0
    if not np.any(ok):
        return 0.0
    return float(np.mean(np.abs(ra[ok] / rr[ok] - 1.0)))


def metrics(a, ref, mask=None):
    """a vs ref ([S,C] float64) の指標辞書。mask (bool [S]) があればその token だけ。

    rel_l2 / cos / max_abs / max_abs_over_max_ref / tok_rel_l2_p99 / tok_rel_l2_max / rms_ratio_mae / n_tokens
    """
    a = np.asarray(a, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if mask is not None:
        a, ref = a[mask], ref[mask]
    n = int(a.shape[0])
    if n == 0:
        return {"n_tokens": 0}
    diff = np.abs(a - ref)
    max_ref = float(np.max(np.abs(ref)))
    tk = token_rel_l2(a, ref)
    fin = tk[np.isfinite(tk)]
    return {
        "n_tokens": n,
        "rel_l2": rel_l2(a, ref),
        "cos": cos_sim(a, ref),
        "max_abs": float(np.max(diff)),
        "max_abs_over_max_ref": (float(np.max(diff)) / max_ref) if max_ref > 0 else 0.0,
        "tok_rel_l2_p99": float(np.percentile(fin, 99)) if fin.size else float("nan"),
        "tok_rel_l2_max": float(np.max(tk)),
        "rms_ratio_mae": rms_ratio_mae(a, ref),
    }


def massive_mask(in_hidden):
    """FP32 in_hidden [S,C] の行 max|x| > MASSIVE_FACTOR * median(行 max|x|) の token。戻り (mask, row_max, median)。"""
    x = np.asarray(in_hidden, dtype=np.float64)
    row_max = np.max(np.abs(x), axis=1)
    med = float(np.median(row_max))
    return row_max > MASSIVE_FACTOR * med, row_max, med


def bf16_round(x):
    """float32 配列を bf16 (RNE) に丸めて float32 で返す (残差丸め下限の見積り用・NaN/Inf は入力に無い前提)。"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def as_sc(x, name="tensor"):
    """[1,S,C] または [S,C] を [S,C] float64 にする (B>1 は未対応 = 明示エラー)。"""
    x = np.asarray(x)
    if x.ndim == 3:
        if x.shape[0] != 1:
            raise ValueError(f"{name}: B=1 のみ対応 (shape={x.shape})")
        x = x[0]
    if x.ndim != 2:
        raise ValueError(f"{name}: [S,C] / [1,S,C] を期待 (shape={x.shape})")
    return x.astype(np.float64)


def as_gate(g, s, c, name="gate"):
    """gate を [1,C] か [S,C] (float64) に整形。[B,C] / [B,1,C] / [B,S,C] / [C] に対応 (B=1)。"""
    g = np.asarray(g, dtype=np.float64)
    while g.ndim > 2:
        if g.shape[0] != 1:
            raise ValueError(f"{name}: B=1 のみ対応 (shape={g.shape})")
        g = g[0]
    if g.ndim == 1:
        g = g[None, :]
    if g.shape[1] != c or g.shape[0] not in (1, s):
        raise ValueError(f"{name}: 形状が [1|S, C={c}] にならない (shape={g.shape})")
    return g


# ---- RoPE / logit ----
def rope_apply(x, cos, sin):
    """x [H,S,D] に rotate_half 型 RoPE を適用 (float64)。

    diffusers CosmosAttnProcessor2_0 は apply_rotary_emb(use_real=True, use_real_unbind_dim=-2) を使う想定:
      x_real, x_imag = x.reshape(..., 2, D/2).unbind(-2) = (x[..., :D/2], x[..., D/2:])
      x_rot = cat([-x_imag, x_real]);  out = x*cos + x_rot*sin   (d と d+D/2 のペア = §6 の「d↔d+64」)
    cos/sin [S,D]。rotate_half の向き・q と k の両方へ適用・qk-norm の後 は §6 の記述と上記からの推定 (diffusers 実ソースは未照合)。
    """
    d = x.shape[-1]
    h = d // 2
    rot = np.concatenate([-x[..., h:], x[..., :h]], axis=-1)
    return x * cos[None] + rot * sin[None]


def to_hsd(x, s, d=HEAD_DIM, name="qk"):
    """q/k_normed を [H,S,D] float64 にする。[B,H,S,D] / [B,S,H,D] / [B,S,H*D] を S の位置で判別 (B=1)。"""
    x = np.asarray(x)
    if x.shape[0] != 1:
        raise ValueError(f"{name}: B=1 のみ (shape={x.shape})")
    x = x[0]
    if x.ndim == 2 and x.shape[0] == s:                           # [S,H*D]
        x = x.reshape(s, -1, d).transpose(1, 0, 2)
    elif x.ndim == 3 and x.shape[1] == s:                         # [H,S,D]
        pass
    elif x.ndim == 3 and x.shape[0] == s:                         # [S,H,D]
        x = x.transpose(1, 0, 2)
    else:
        raise ValueError(f"{name}: S={s} の位置を判別できない (shape={x.shape})")
    return x.astype(np.float64)


def attn_logit_extrema_offline(q_normed, k_normed, cos, sin):
    """attn1 の logit (RoPE 後 q·k^T / sqrt(D)) の max/min と位置を float64 で返す。

    q_normed / k_normed: golden の dit_b{N}_attn1_{q,k}_normed (B=1)。cos/sin: dit_rope_{cos,sin} ([S,D] に reshape 可能なこと)。
    戻り: dict(max, min, argmax=(head,qi,ki), argmin=(...))
    """
    cos = np.asarray(cos, dtype=np.float64)
    sin = np.asarray(sin, dtype=np.float64)
    d = cos.shape[-1]
    cos = cos.reshape(-1, d)
    sin = sin.reshape(-1, d)
    s = cos.shape[0]
    q = rope_apply(to_hsd(q_normed, s, d, "q_normed"), cos, sin)
    k = rope_apply(to_hsd(k_normed, s, d, "k_normed"), cos, sin)
    sc = 1.0 / math.sqrt(q.shape[-1])
    best_max, best_min = (-np.inf, None), (np.inf, None)
    for h in range(q.shape[0]):
        lg = (q[h] @ k[h].T) * sc
        i = int(np.argmax(lg))
        j = int(np.argmin(lg))
        mx, mn = float(lg.flat[i]), float(lg.flat[j])
        if mx > best_max[0]:
            best_max = (mx, (h, i // lg.shape[1], i % lg.shape[1]))
        if mn < best_min[0]:
            best_min = (mn, (h, j // lg.shape[1], j % lg.shape[1]))
    return {"max": best_max[0], "min": best_min[0], "argmax": best_max[1], "argmin": best_min[1]}


# ============================================================
# golden 読み (遅延・manifest 記録)
# ============================================================
class Golden:
    """safetensors を safe_open で遅延読みし、読んだ tensor の内容 sha256 を manifest に記録する。"""

    def __init__(self, path):
        from safetensors import safe_open
        self.path = path
        self._f = safe_open(path, framework="np")
        self._keys = set(self._f.keys())
        self.manifest = {}

    def has(self, key):
        return key in self._keys

    def keys(self):
        return self._keys

    def get(self, key):
        if key not in self._keys:
            raise KeyError(key)
        t = np.ascontiguousarray(self._f.get_tensor(key))
        if key not in self.manifest:
            self.manifest[key] = {
                "sha256": hashlib.sha256(t.tobytes()).hexdigest(),
                "dtype": str(t.dtype),
                "shape": list(t.shape),
            }
        return t

    def close(self):
        self._f = None


def detect_blocks(keys):
    """FP32 の in_hidden と out が揃う block index (昇順)。"""
    out = []
    for k in keys:
        if k.startswith("dit_b") and k.endswith("_in_hidden_f32") and "_tfbf16_" not in k:
            n = k[len("dit_b"):].split("_", 1)[0]
            if n.isdigit() and f"dit_b{n}_out_f32" in keys:
                out.append(int(n))
    return sorted(set(out))


# ============================================================
# block 解析
# ============================================================
def _load_block(g, b, tf):
    """block b の (in, out, {branch: (y, gate)}) を [S,C]/gate 整形済みで返す。tf=True は tfbf16 キー。"""
    p = f"dit_b{b}_tfbf16" if tf else f"dit_b{b}"
    hin = as_sc(g.get(f"{p}_in_hidden_f32"), f"{p}_in_hidden")
    out = as_sc(g.get(f"{p}_out_f32"), f"{p}_out")
    s, c = hin.shape
    br = {}
    for name in BRANCHES:
        y = as_sc(g.get(f"{p}_{name}_out_f32"), f"{p}_{name}_out")
        gt = as_gate(g.get(f"{p}_{GATE_NAME[name]}_gate_f32"), s, c, f"{p}_{GATE_NAME[name]}_gate")
        br[name] = (y, gt)
    return hin, out, br


def analyze_block(g, b):
    """1 block の解析結果 dict。tfbf16 キーが無ければ tf 部は省略。"""
    hin, out, br = _load_block(g, b, tf=False)
    s, c = hin.shape
    mask, row_max, med = massive_mask(hin)
    groups = {"all": None, "massive": mask, "non_massive": ~mask}
    res = {
        "block": b, "S": int(s), "C": int(c),
        "gate_shapes": {n: list(np.asarray(g.get(f"dit_b{b}_{GATE_NAME[n]}_gate_f32")).shape) for n in BRANCHES},
        "massive": {"factor": MASSIVE_FACTOR, "median_row_max": med, "n_massive": int(mask.sum()),
                    "max_row_max": float(row_max.max()), "massive_token_idx": [int(i) for i in np.nonzero(mask)[0]]},
        "out_max_abs": float(np.max(np.abs(out))), "in_max_abs": float(np.max(np.abs(hin))),
    }
    gy_ref = {n: br[n][1] * br[n][0] for n in BRANCHES}
    sigma_ref = sum(gy_ref.values())
    delta_ref = out - hin
    # (2) FP32 側恒等式: out - in == Σ g⊙y
    ident = metrics(delta_ref, sigma_ref)
    ident["rel_l2_vs_out"] = rel_l2(out, hin + sigma_ref)          # |out| 基準 (fp32 丸め 6e-8 を見る補助)
    ref_el = np.abs(hin) + sum(np.abs(br[n][1] * br[n][0]) for n in BRANCHES)
    ident["ulp_err"] = float(np.max(np.abs(delta_ref - sigma_ref) / (2.0 ** -24 * np.maximum(ref_el, 1e-30))))
    res["fp32_identity"] = ident
    if not (math.isfinite(ident["rel_l2"]) and math.isfinite(ident["ulp_err"])):
        v = "STOP"                                                  # 非有限 (NaN/Inf) は無条件に止める
    elif ident["rel_l2"] <= IDENT_PASS:
        v = "PASS"
    elif ident["ulp_err"] <= IDENT_ULP_OK:
        v = "PASS(ulp)"
    elif ident["rel_l2"] > IDENT_STOP:
        v = "STOP"
    else:
        v = "WARN"
    res["fp32_identity_verdict"] = v

    if not g.has(f"dit_b{b}_tfbf16_out_f32"):
        res["tfbf16"] = None
        return res

    hin_t, out_t, br_t = _load_block(g, b, tf=True)
    # tfbf16 側の同計算 (不一致 = bf16 残差丸め量・合否なし)
    sigma_tf = sum(br_t[n][1] * br_t[n][0] for n in BRANCHES)
    res["tfbf16_identity"] = metrics(out_t - hin_t, sigma_tf)
    # 残差丸めの下限見積り: FP32 out を bf16 に丸めただけの誤差
    out_r = bf16_round(out.astype(np.float32)).astype(np.float64)
    res["bf16_round_floor_out"] = metrics(out_r, out)
    tf = {"out": {}, "delta": {}, "sum": {}, "branches": {}}
    for gname, m in groups.items():
        tf["out"][gname] = metrics(out_t, out, m)
        tf["delta"][gname] = metrics(out_t - hin_t, delta_ref, m)
        tf["sum"][gname] = {
            "tf_gate": metrics(sigma_tf, sigma_ref, m),
            "fp32_gate": metrics(sum(br[n][1] * br_t[n][0] for n in BRANCHES), sigma_ref, m),
        }
        tf["branches"][gname] = {}
        for n in BRANCHES:
            y_ref, g_ref = br[n]
            y_t, g_t = br_t[n]
            tf["branches"][gname][n] = {
                "y": metrics(y_t, y_ref, m),
                "gy_tf_gate": metrics(g_t * y_t, g_ref * y_ref, m),
                "gy_fp32_gate": metrics(g_ref * y_t, g_ref * y_ref, m),
            }
    res["tfbf16"] = tf
    return res


# ============================================================
# 出力整形
# ============================================================
def _f(x):
    return f"{x:.3e}" if isinstance(x, float) else str(x)


def format_report(report):
    L = []
    L.append(f"golden: {report['golden']}")
    L.append(f"massive 判定 (凍結定数): FP32 in_hidden の行 max|x| > {MASSIVE_FACTOR:g} x median_t / 合格 {IDENT_PASS:g} / 止める {IDENT_STOP:g}")
    L.append("")
    L.append("[1] FP32 恒等式 out - in vs Σ g⊙y (判定対象)")
    L.append("  block  rel_l2      cos       max_abs     ulp_err(elem)  rel_l2(vs out)  verdict")
    for r in report["blocks"]:
        i = r["fp32_identity"]
        L.append(f"  b{r['block']:<4} {_f(i['rel_l2']):<11} {i['cos']:.8f} {_f(i['max_abs']):<11} "
                 f"{i['ulp_err']:<14.2f} {_f(i['rel_l2_vs_out']):<15} {r['fp32_identity_verdict']}")
    L.append("")
    L.append("[2] massive token (FP32 in_hidden 行 max|x| 基準)")
    for r in report["blocks"]:
        m = r["massive"]
        L.append(f"  b{r['block']}: n_massive={m['n_massive']}/{r['S']} median_row_max={_f(m['median_row_max'])} "
                 f"max_row_max={_f(m['max_row_max'])} idx(先頭)={m['massive_token_idx'][:8]}  gate shape={r['gate_shapes']['attn1']}")
    L.append("")
    for r in report["blocks"]:
        tf = r.get("tfbf16")
        if tf is None:
            L.append(f"[b{r['block']}] tfbf16 キー無し (省略)")
            continue
        L.append(f"[3] b{r['block']} tfbf16 vs FP32  (out_max_abs={_f(r['out_max_abs'])})")
        L.append(f"  tfbf16 恒等式 (out-in vs Σ g⊙y・bf16 残差丸め量): rel_l2={_f(r['tfbf16_identity']['rel_l2'])}")
        L.append(f"  bf16 丸め下限 (FP32 out を bf16 化しただけ): rel_l2={_f(r['bf16_round_floor_out']['rel_l2'])}")
        L.append("  量 / 群            rel_l2      cos         max_abs     max/max|ref| tok_p99     tok_max     rmsMAE")

        def row(label, mt):
            if mt.get("n_tokens", 0) == 0:
                return f"  {label:<20} (token 0 件)"
            return (f"  {label:<20} {_f(mt['rel_l2']):<11} {mt['cos']:.8f}  {_f(mt['max_abs']):<11} "
                    f"{_f(mt['max_abs_over_max_ref']):<12} {_f(mt['tok_rel_l2_p99']):<11} {_f(mt['tok_rel_l2_max']):<11} {_f(mt['rms_ratio_mae'])}")
        for gname in ("all", "massive", "non_massive"):
            L.append(f"  -- 群 {gname}")
            L.append(row("out", tf["out"][gname]))
            L.append(row("delta(out-in)", tf["delta"][gname]))
            L.append(row("Σ (tf gate)", tf["sum"][gname]["tf_gate"]))
            L.append(row("Σ (fp32 gate)", tf["sum"][gname]["fp32_gate"]))
            for n in BRANCHES:
                bm = tf["branches"][gname][n]
                L.append(row(f"{n} y", bm["y"]))
                L.append(row(f"{n} g*y (tf gate)", bm["gy_tf_gate"]))
                L.append(row(f"{n} g*y (fp32 gate)", bm["gy_fp32_gate"]))
        L.append("")
    lg = report.get("logit_b25_attn1")
    L.append("[4] block25 attn1 logit (step0 cond・オフライン: q/k_normed + RoPE)")
    if lg is None:
        L.append("  (q/k_normed か rope キーが無いため未計算)")
    else:
        L.append(f"  max={lg['max']:.4f} at (head,q,k)={lg['argmax']}  min={lg['min']:.4f} at {lg['argmin']}")
        if lg.get("golden_running_max") is not None:
            L.append(f"  golden running max (全 step・meta)={lg['golden_running_max']:.4f} min={lg['golden_running_min']:.4f}  "
                     f"→ {lg['verdict']}")
    L.append("")
    L.append("[5] 判定")
    L.append(f"  FP32 恒等式: {report['verdict']['identity']}  / P6: {report['verdict']['p6']}")
    return "\n".join(L)


def run(golden_path, out_dir, meta_path=None, blocks=None, logit_block=25, overwrite=False):
    if not overwrite:                                                    # 既存の ruler 出力を黙って上書きしない
        ex = [n for n in ("ruler.json", "ruler.txt", "ruler_manifest.json") if os.path.exists(os.path.join(out_dir, n))]
        if ex:
            raise FileExistsError(f"既存の ruler 出力を上書きしない: {[os.path.join(out_dir, n) for n in ex]} (--overwrite で明示)")
    g = Golden(golden_path)
    keys = g.keys()
    bl = blocks if blocks else detect_blocks(keys)
    if not bl:
        raise SystemExit("[ruler] FAIL: in_hidden/out の揃う block が golden に無い")
    report = {"golden": golden_path,
              "constants": {"MASSIVE_FACTOR": MASSIVE_FACTOR, "IDENT_PASS": IDENT_PASS, "IDENT_STOP": IDENT_STOP,
                            "IDENT_ULP_OK": IDENT_ULP_OK, "LOGIT_MATCH_RTOL": LOGIT_MATCH_RTOL},
              "blocks": [analyze_block(g, b) for b in bl]}
    # logit
    lg = None
    qk = f"dit_b{logit_block}_attn1_q_normed_f32"
    kk = f"dit_b{logit_block}_attn1_k_normed_f32"
    if all(g.has(k) for k in (qk, kk, "dit_rope_cos_f32", "dit_rope_sin_f32")):
        lg = attn_logit_extrema_offline(g.get(qk), g.get(kk), g.get("dit_rope_cos_f32"), g.get("dit_rope_sin_f32"))
        lg["verdict"] = "meta 無し (P6 要否は判定できない)"
        if meta_path and os.path.isfile(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            ent = meta.get("attn_logit", {}).get(f"dit/block{logit_block:02d}_attn1_logit")
            if ent:
                lg["golden_running_max"] = float(ent["max"])
                lg["golden_running_min"] = float(ent["min"])
                # 非対称判定: running は全 step (cond+uncond) の最大なので step0 cond のオフライン値 M0 は M0 <= running が正。
                tol_mx = LOGIT_MATCH_RTOL * abs(ent["max"])
                tol_mn = LOGIT_MATCH_RTOL * abs(ent["min"])
                if not (math.isfinite(lg["max"]) and math.isfinite(lg["min"])):
                    state, msg = "STOP", "非有限の logit (STOP)"
                elif lg["max"] > ent["max"] + tol_mx or lg["min"] < ent["min"] - tol_mn:
                    state, msg = "STOP", "M0 が running を超過 = RoPE 適用/layout の推定誤り (STOP)"
                elif lg["max"] < ent["max"] - tol_mx:
                    state, msg = "要", "M0 < running = 最大は別 step か uncond (P6 要)"
                else:
                    state, msg = "不要", "step0 cond で一致 = 最大 logit は step0 (P6 不要)"
                lg["verdict"] = msg
                lg["p6_state"] = state
                lg["step0_matches_running_max"] = state == "不要"
    report["logit_b25_attn1"] = lg
    ident_v = [r["fp32_identity_verdict"] for r in report["blocks"]]
    ident = "STOP" if "STOP" in ident_v else ("WARN" if "WARN" in ident_v else
                                              ("PASS(ulp)" if "PASS(ulp)" in ident_v else "PASS"))
    p6 = "判定不能"
    if lg is not None and "p6_state" in lg:
        p6 = lg["p6_state"]
    report["verdict"] = {"identity": ident, "p6": p6}
    report["manifest"] = g.manifest
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ruler.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    txt = format_report(report)
    with open(os.path.join(out_dir, "ruler.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    with open(os.path.join(out_dir, "ruler_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(g.manifest, f, ensure_ascii=False, indent=1)
    print(txt)
    return report


# ============================================================
# 旧 ruler.json との比較 (massive 添字の全件化で作り直した新 ruler が、添字以外は旧版と一致することの確認)
# ============================================================
def compare_reports(new, old, ignore=("massive_token_idx",), rtol=0.0):
    """new / old (ruler.json を json.load したもの) を再帰的に比べ、差のリストを返す (空 = 添字以外一致)。

    ignore のキー (massive_token_idx) は完全一致を要求せず、「old が new の先頭一致 (旧版の [:64] 切り詰め) または完全一致」かつ
    new の長さ == 同じ辞書の n_massive を要求する (全件保存の確認)。float は rtol=0 なら完全一致 (CPU・決定的なので既定は厳密)。
    """
    diffs = []

    def walk(a, b, p):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k in ignore:
                    if k in a and k in b:
                        na, ob = a[k], b[k]
                        if list(na[:len(ob)]) != list(ob):
                            diffs.append(f"{p}/{k}: 旧版 (切り詰め可) が新版の先頭と一致しない")
                        if "n_massive" in a and len(na) != a["n_massive"]:
                            diffs.append(f"{p}/{k}: 全件でない (len={len(na)} n_massive={a['n_massive']})")
                    else:
                        diffs.append(f"{p}/{k}: キーが片側のみ")
                elif k not in a or k not in b:
                    diffs.append(f"{p}/{k}: キーが {'旧' if k not in a else '新'}版のみ")
                else:
                    walk(a[k], b[k], f"{p}/{k}")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                diffs.append(f"{p}: 長さ {len(a)} vs {len(b)}")
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    walk(x, y, f"{p}[{i}]")
        elif isinstance(a, float) or isinstance(b, float):
            try:
                fa, fb = float(a), float(b)
            except (TypeError, ValueError):
                diffs.append(f"{p}: {a!r} vs {b!r}")
                return
            same = fa == fb or (math.isnan(fa) and math.isnan(fb)) or abs(fa - fb) <= rtol * max(abs(fa), abs(fb))
            if not same:
                diffs.append(f"{p}: {fa!r} vs {fb!r}")
        elif a != b:
            diffs.append(f"{p}: {a!r} vs {b!r}")
    walk(new, old, "")
    return diffs


# ============================================================
# selftest (golden 不要の純関数検査)
# ============================================================
def selftest():
    ok = True
    rng = np.random.default_rng(0)
    x = rng.standard_normal((8, 16))
    ok &= rel_l2(x, x) == 0.0 and abs(cos_sim(x, x) - 1) < 1e-12
    ok &= abs(rel_l2(x * 1.01, x) - 0.01) < 1e-9
    r = bf16_round(np.array([1.0, 1.00390625, 3.14159274], dtype=np.float32))
    ok &= float(r[0]) == 1.0 and float(r[1]) == 1.0          # 1.00390625 = 1+2^-8 は bf16 の中点 → 偶数丸めで 1.0
    h = np.ones((4, 8))
    h[2, 3] = 1000.0
    m, _, _ = massive_mask(h)
    ok &= m.tolist() == [False, False, True, False]
    print("[ruler selftest]", "PASS" if ok else "FAIL")
    return bool(ok)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")        # cp932 コンソールで Σ / ⊙ が落ちないように
    ap = argparse.ArgumentParser(description="Anima A2-P P1: tf-bf16 物差し作り直し (golden_a2 のみ・重み不要)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--golden", help="golden_a2 の safetensors")
    ap.add_argument("--meta", default=None, help="meta_golden_a2.json (logit running max との照合用・任意)")
    ap.add_argument("--out-dir", dest="out_dir", help="ruler.json / ruler.txt / ruler_manifest.json の出力先")
    ap.add_argument("--blocks", default=None, help="カンマ区切り block index (既定: golden から自動検出)")
    ap.add_argument("--logit-block", dest="logit_block", type=int, default=25)
    ap.add_argument("--overwrite", action="store_true", help="--out-dir の既存 ruler.json / ruler.txt / ruler_manifest.json の上書きを許可")
    ap.add_argument("--compare-with", dest="compare_with", default=None,
                    help="旧 ruler.json。新しく作った ruler.json と比べ、massive_token_idx (全件化) 以外の差があれば exit 1")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not a.golden or not a.out_dir:
        ap.error("--golden と --out-dir が必要")
    bl = [int(x) for x in a.blocks.split(",")] if a.blocks else None
    old = None
    if a.compare_with:                                                   # run の前に旧版を読む・出力先と同一なら拒否 (上書き後に自分と比べて必ず PASS する事故の防止)
        tgt = os.path.join(a.out_dir, "ruler.json")
        cw = os.path.abspath(a.compare_with)
        if cw == os.path.abspath(tgt) or (os.path.exists(tgt) and os.path.exists(cw) and os.path.samefile(cw, tgt)):
            ap.error("--compare-with が出力先の ruler.json と同じ: 旧版を別の場所に置くか --out-dir を新しいパスにする")
        with open(a.compare_with, encoding="utf-8") as f:
            old = json.load(f)
    try:
        rep = run(a.golden, a.out_dir, a.meta, bl, a.logit_block, overwrite=a.overwrite)
    except FileExistsError as e:
        print(f"[ruler] {e}", file=sys.stderr)
        sys.exit(2)
    if a.compare_with:
        new = json.loads(json.dumps(rep, ensure_ascii=False, default=float))
        diffs = compare_reports(new, old)
        print(f"[ruler] 旧 ruler.json との比較 ({a.compare_with}): 添字以外の差 {len(diffs)} 件")
        for d in diffs[:50]:
            print("  DIFF", d)
        if diffs:
            sys.exit(1)
    sys.exit(1 if "STOP" in (rep["verdict"]["identity"], rep["verdict"]["p6"]) else 0)   # logit の STOP も 1


if __name__ == "__main__":
    main()
