# -*- coding: utf-8 -*-
"""Anima A2-P / P3 (段 1): 計画方式の DiT block 模擬 (PyTorch CPU・diffusers forward は使わない)。

目的 (docs/anima-plan.md §5.3 P3・§6):
  A2-2 の C++ block が「何をどの順で計算し、どこで丸めるか」の仕様書を兼ねる模擬。§6 の構造確定値どおりに
  DiT block (attn1 → attn2 → ff) を自前で書き、golden (FP32 run / tf-bf16) と突き合わせる。
  重みは P2 の名前対応表 JSON 経由で on-disk safetensors から safe_open で遅延読み (bf16 → FP32 は厳密)。

モード (Policy):
  fp32           忠実度の検証用。全て FP32。golden の FP32 run と全中間量 rel_l2 <= 1e-5 を狙う。
                 attn1 の RoPE / head layout も本スクリプト独自の実装で、golden の attn1 出力との一致で確かめる。
  scheme_f16out  計画方式 (枝出力 FP16 案)。
  scheme_f32out  計画方式 (枝出力 FP32 案)。f16out との差は「枝の最終 GEMM (out_proj / ff down) の出力を FP16 に丸めるか」だけ。
  bf16_fr        参考。diffusers の bf16 実走 (全 op 出力を bf16 に丸め・残差も bf16) の模擬。tf-bf16 golden との整合確認用。
入力 2 通り:
  chained        block 入力 (golden FP32 in_hidden) から attn1 → attn2 → ff を模擬自身の出力で連鎖。
  isolated       枝ごとに FP32 golden から枝入力の残差を作る (attn1: in_hidden / attn2: in + g1*y1 / ff: in + g1*y1 + g2*y2)。
                 枝の誤差が上流の誤差で汚れない。

演算順と丸め点 (これが C++ の仕様。[R:x] は x への丸め点・x = f16/bf16/なし(FP32)):
  変調 (adaLN-LoRA・枝 i = 1,2,3 = norm1/2/3):
    e = SiLU(embedded_timestep)                     scheme: FP32 (exp は double で計算して FP32 へ戻す = K3)
    lora = e @ W1^T          (bias なし)            scheme: FP32 GEMM・重み FP32 (bf16 から厳密に上げたもの)
    m = lora @ W2^T + temb   (temb 6144 全体を加算) scheme: FP32
    shift, scale, gate = chunk3(m)  (この順)        各 [B,1,C]
    bf16_fr のみ上記の各 op 出力を bf16 に丸める (eager bf16 の挙動)。
  枝の入力:
    n = LayerNorm(x)  eps 1e-6・affine なし・分散は 2 パス (mean → Σ(x-mean)^2)  FP32 (x は FP32 残差)
    h = n * (1 + scale) + shift                     FP32 (= golden の norm{i}_mod)
    a = [R:act] h        <- GEMM 入力へ丸め (scheme: FP16)
  attn (attn1 = self / attn2 = cross。to_q/k/v/out は bias なし):
    q = [R:act] a @ Wq^T                  GEMM: act 入力 x act 重み・FP32 累積・出力を act に丸め
    k, v = [R:act] (a | ctx[R:act]) @ Wk^T, Wv^T      attn2 は ctx (512 全長・mask なし・zero pad 行も分母に寄与) から
    head 分割: [B,S,H*Dh] -> [B,S,H,Dh] -> [B,H,S,Dh]   (Dh が連続。H=16・Dh=128)
    qn = [R:act] RMSNorm_head(q) * w_q    head 単位 Dh=128・eps 1e-5・FP32 計算で 1 回だけ丸め (重み w は scheme: FP16)
    kn = 同上 (w_k)                        v には norm なし
    RoPE (attn1 のみ・qn/kn の後): out = x*cos + rotate_half(x)*sin ; rotate_half(x) = cat(-x[Dh/2:], x[:Dh/2])  (d <-> d+Dh/2)
                                    FP32 計算 (cos/sin は FP32 表) -> [R:act]
    S = (q K^T) * Dh^-0.5   FP16 入力・FP32 累積・FP32 のまま
    P = softmax            scheme: オンライン softmax (src/kernels/attention_fast.cu と同じ順: key を 16 本ずつのタイル・
                           行ごとの running max m・P~ = exp(S - m_new) を [R:f16] して P~ @ V (FP32 累積)・
                           acc は max 更新のたびに exp(m_old-m_new) 倍・l は丸める前の P~ の FP32 和・最後に acc * (1/l) を [R:act])
                           fp32 / bf16_fr: 厳密 softmax (P を p 型に丸めて P @ V)。
    pv = [R:act] (P V) -> [B,S,H*Dh] に戻す
    y = pv @ Wo^T          GEMM: FP32 累積・出力を [R:branch_out] (f16out: FP16 / f32out: FP32)
  ff:
    u = [R:act] a @ W_up^T                 (= golden の ff_pre_gelu)
    g = [R:act] GELU_erf(u)                FP32 計算 (diffusers GELU 既定 approximate="none")
    y = g @ W_down^T                       FP32 累積・出力を [R:branch_out]
  残差 (FP32・scheme では丸めない):
    x = fmaf(gate, y, x)                   gate は FP32 のまま (y が FP16 丸めでも gate を FP16 にしない)。scheme は積を丸めず 1 回丸め
                                           (gated_residual_add.cu の fmaf を double 経由で近似。積は正確・加算 -> float32 の 2 段丸めのため
                                           fmaf と最終 ulp でごくまれに異なりうる)。fp32 モードは golden (diffusers eager)
                                           に合わせて gate*y と加算の 2 回丸め。bf16_fr は gate*y と加算の各々を bf16 に丸める。
  重み: scheme の GEMM 重みと qk-norm 重みは FP16 (bf16 -> FP16 の RNE。A2-0 の cast 0 化・非可逆は P4 が見る)。
        変調の linear_1/2 は FP32 (bf16 から厳密)。fp32 は全て FP32・bf16_fr は元の bf16 のまま。

計画に無く本スクリプトで決めた細部 (報告済み・変えたい場合は Policy を変えるだけ):
  (a) qk-norm の出力を FP16 に丸めてから RoPE する (round_qknorm_out=True)。C++ で norm+rope を融合して間の丸めを省く場合は False で再計測
      (False は RoPE 前の丸めだけを外す。attention 直前の q/k は attn1/attn2 とも常に FP16 へ丸める = attention_fast の入力型)。
  (b) scheme の attention は kernel どおりのタイル式オンライン softmax (P~ は未正規化・running max 基準)。
  (c) ② の判定 (2026-10-30 ユーザー決裁で確定): gy_fp32_gate の rel_l2 を chained / isolated の両方で、群 all と
      (massive token がある block では) 群 massive について P1 の物差し以下を要求する。non_massive は表示のみ。枝出力 FP16/FP32 の推奨は
      出さず、比較表 (余裕・合否・delta/out・massive) を出すだけ (選ぶのはユーザー)。

  fp32_wrt_{all,f16path,gemm}  P4。計算は全て FP32 で、重みだけ FP16 へ往復する (all = block 内の全重み / f16path = FP16 経路の重み全部 =
                 GEMM + qk-norm / gemm = GEMM 行きのみ)。重み変換だけの寄与を分離する。FP32/FP16 の分類は src/models/anima_dit_names.hpp
                 の anima_dit_path と同じ (変調 linear だけ FP32 経路・weight_path / ondisk_path が Python 側の鏡)。

実行 (研究機 CPU・R-b②。--ruler-json は必須 = P1 の ruler.json):
  models/anima/.venv/Scripts/python.exe scripts/dollma_anima_block_sim.py --golden <golden_a2.safetensors>       --weights <anima-base-v1.0.safetensors> --name-map docs/logs/anima-a2/prep/p2/anima_name_map.json       --ruler-json docs/logs/anima-a2/prep/p1/ruler.json --out-dir <dir> [--export-slim models/anima/golden_a2_slim]
終了コード: 0 PASS / 1 STOP (P3 または P4) / 2 HOLD (保留帯・PL に返す) / 3 例外終了 / 4 INCOMPLETE (物差し不足・必須キー欠落・
  block 集合が ruler.json と違う・P4 モード不足・massive 定数/添字が P1 と不一致・入力モードが片方だけ・--smoke 等 = 合否を出せない) /
  5 PASS だが b25 logit 照合が不一致・欠落 (判定とは別の警告) / 6 入力不正 (golden の manifest sha256 が P1 の ruler.json と不一致 =
  別 golden / 再ダンプ。計算前に停止)。txt の先頭行に判定とその出所 (STOP/INCOMPLETE の理由) を 1 行で出す。
  --smoke: 部分集合・モード不足を承知のスモーク。判定は常に INCOMPLETE (exit 4)。
uncond golden (A2-2 U0): 捕捉種別は golden 自体 (dit_b0_in_ctx_f32 が pos/neg_adapter_out_512_f32 のどちらと bit 一致か) で判定する
  (meta が無くても決まる・判定不能や meta との食い違い・meta の io_sha256 不一致は exit 6 で計算前に停止)。--export-slim は
  models/anima/golden_a2_slim/uncond/ 配下 (cond は uncond/ に出せない)。slim の manifest・safetensors metadata・block_sim.json に capture_phase を記録する。
N_floor: --nfloor-only --nfloor-out <json> [--ruler-json <ruler.json>] [--meta <meta>]。変種は gemm_f64_accumulate の 1 種に固定
  (NFLOOR_VARIANT_DESC)。出力スキーマは run_nfloor の docstring。既存ファイルは --nfloor-overwrite 無しでは上書きしない。
P5 (--export-slim): block ごとに golden 抜粋 (sha256 一致検証) + 模擬派生を models/anima/golden_a2_slim/ 配下だけに書く。
  模擬派生 (sim_*) は正解ではない。
"""
import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import dollma_anima_a2_ruler as R   # P1 (Golden / metrics / massive_mask / analyze_block)

# ---- 判定定数 (P3 の合格 / 停止条件・計画どおり) ----
FID_PASS = 1e-5          # ① fp32 vs golden の全中間量 rel_l2 の合格上限
FID_STOP = 1e-3          # ① これを超えたら構造不一致 (§6 見直し)・間は保留帯
BLOCK_PREFIX = "transformer_blocks."
BRANCHES = ("attn1", "attn2", "ff")
ALL_MODES = ("fp32", "scheme_f16out", "scheme_f32out", "bf16_fr")
P4_MODES = ("fp32_wrt_all", "fp32_wrt_f16path", "fp32_wrt_gemm")   
SCHEME_MODES = ("scheme_f16out", "scheme_f32out")
INPUT_MODES = ("chained", "isolated")


# ============================================================
# Policy (丸め点の定義)
# ============================================================
@dataclass(frozen=True)
class Policy:
    name: str
    act: str                 # GEMM 入出力・qk-norm/rope 出力・P V 出力の保存型 "f32"|"f16"|"bf16"
    weight: str              # GEMM 重みの型
    qknorm_weight: str       # qk-norm 重みの型 (scheme は FP16 = 2026-10-27 確定)
    mod_weight: str          # 変調 linear の重みの型 (scheme は FP32)
    elem: str                # 変調・LN・残差の要素演算の丸め型 ("f32" = 丸めなし / "bf16" = 各 op 出力を bf16 へ)
    branch_out: str          # 枝の最終 GEMM 出力の型
    attn: str                # "online" (kernel 式) | "exact"
    p_round: str             # P の丸め型
    round_qknorm_out: bool = True    # qk-norm 出力 (RoPE 前) を act へ丸めるか。attention 直前の q/k 丸め (M3) はこれと無関係に常に行う
    rms_double_round: bool = False   # diffusers の RMSNorm (重み bf16/fp16 のとき正規化値を先に重み型へ丸めてから重みを掛ける)
    fma_residual: bool = False       # 残差更新を fmaf 相当 (1 回丸め) にするか。scheme は True (gated_residual_add.cu の fmaf)・
                                     # fp32 は False (diffusers eager の 2 回丸め = golden と揃える)
    wrt: str = "none"                # P4: 重み往復 (bf16 -> FP16 -> FP32) の集合 "none"|"all"|"f16path"|"gemm"
    gemm_acc: str = "f32"            # 線形層 GEMM (Sim.gemm と変調の 2 つの matmul) の累積型 "f32" (既定・現行)|"f64" (N_floor 変種のみ)


POLICIES = {
    "fp32": Policy("fp32", "f32", "f32", "f32", "f32", "f32", "f32", "exact", "f32"),
    "scheme_f16out": Policy("scheme_f16out", "f16", "f16", "f16", "f32", "f32", "f16", "online", "f16", fma_residual=True),
    "scheme_f32out": Policy("scheme_f32out", "f16", "f16", "f16", "f32", "f32", "f32", "online", "f16", fma_residual=True),
    "bf16_fr": Policy("bf16_fr", "bf16", "bf16", "bf16", "bf16", "bf16", "bf16", "exact", "bf16", rms_double_round=True),
    # P4: 計算は全て FP32 (fp32 と同じ)・重みだけ FP16 往復 = 重み変換だけの寄与を分離する
    # 往復集合: all = block 内の全重み / f16path = FP16 経路の重み全部 (GEMM + qk-norm = §5 計画の側) / gemm = GEMM 行きのみ (_wf32 案側・参考)
    "fp32_wrt_all": Policy("fp32_wrt_all", "f32", "f32", "f32", "f32", "f32", "f32", "exact", "f32", wrt="all"),
    "fp32_wrt_f16path": Policy("fp32_wrt_f16path", "f32", "f32", "f32", "f32", "f32", "f32", "exact", "f32", wrt="f16path"),
    "fp32_wrt_gemm": Policy("fp32_wrt_gemm", "f32", "f32", "f32", "f32", "f32", "f32", "exact", "f32", wrt="gemm"),
}

_DT = {"f16": torch.float16, "bf16": torch.bfloat16}


def rnd(x, kind):
    """FP32 container の値を kind へ RNE で丸めて FP32 container へ戻す。"f32" は恒等。"""
    if kind == "f32":
        return x
    return x.to(_DT[kind]).to(torch.float32)


@dataclass(frozen=True)
class Dims:
    heads: int = 16
    head_dim: int = 128
    eps_ln: float = 1e-6
    eps_qk: float = 1e-5
    kv_tile: int = 16        # attention_fast.cu の WF_N
    q_chunk: int = 512       # exact attention の行チャンク (メモリ用・結果に影響しない)


def kind_of_weight(rel):
    """block 内の相対名 → 重みの種別 "gemm" | "qknorm" | "mod"。"""
    if ".norm_q." in rel or ".norm_k." in rel:
        return "qknorm"
    if rel.startswith("norm") and ".linear_" in rel:
        return "mod"
    return "gemm"


def weight_path(rel):
    """block 内相対名 (diffusers 名) → 経路 "f32" | "f16"。C++ の正本 src/models/anima_dit_names.hpp の anima_dit_path と同じ分類:
    変調 linear (norm{1,2,3}.linear_{1,2}) だけ FP32 経路・GEMM と qk-norm 重みは FP16 経路。"""
    return "f32" if kind_of_weight(rel) == "mod" else "f16"


_ONDISK_F32 = re.compile(r"^(net\.)?(blocks\.\d+\.adaln_modulation_(self_attn|cross_attn|mlp)\.[12]\.weight|"
                         r"final_layer\.adaln_modulation\.[12]\.weight|t_embedder\.1\.linear_[12]\.weight|t_embedding_norm\.weight)$")


def ondisk_path(name):
    """on-disk 名 → 経路 (anima_dit_path の Python 鏡。全 685 名で FP32 173 / FP16 512 になること・hpp との一致をテストで見る)。"""
    return "f32" if _ONDISK_F32.match(name) else "f16"


def _in_wrt_set(rel, wrt):
    k = kind_of_weight(rel)
    if wrt == "all":
        return True
    if wrt == "f16path":
        return weight_path(rel) == "f16"
    if wrt == "gemm":
        return k == "gemm"
    return False


def prepare_weights(raw, pol):
    """raw {block 内相対名: FP32 tensor} → policy の型に丸めた FP32 container の dict。

    pol.wrt != "none" (P4) のときは、その集合の重みを FP16 へ往復 (bf16 由来 FP32 -> FP16 RNE -> FP32) する。計算型は変えない。
    """
    out = {}
    for rel, w in raw.items():
        k = kind_of_weight(rel)
        kind = {"gemm": pol.weight, "qknorm": pol.qknorm_weight, "mod": pol.mod_weight}[k]
        v = rnd(w.to(torch.float32), kind)
        if pol.wrt != "none" and _in_wrt_set(rel, pol.wrt):
            v = rnd(v, "f16")
        out[rel] = v
    return out


# ============================================================
# 模擬本体
# ============================================================
class Sim:
    """1 policy ぶんの block 模擬。テンソルは全て FP32 container ([B,S,C])・丸めは rnd() で明示。"""

    def __init__(self, pol, dims=Dims()):
        self.pol = pol
        self.dims = dims
        self.nonfinite = 0
        self.nf_where = {}       # 丸め点の名前 -> 非有限になった要素数 (どの丸め点で FP16 オーバーフロー等が出たか)
        self.logit = {}          # 枝名 -> (max, min) (S の scale 後・RoPE 後)
        self.mod_m = {}          # 枝 i -> 変調 m [B,3C] (chunk 前)
        self.roped = {}          # attn1 の RoPE 後 q/k ([B,H,S,Dh]・P5 用)

    # ---- 丸め ----
    def r(self, x, kind, where="?"):
        y = rnd(x, kind)
        if kind != "f32":
            n = int((~torch.isfinite(y)).sum())                  # FP16 オーバーフロー等の検出
            if n:
                self.nonfinite += n
                self.nf_where[where] = self.nf_where.get(where, 0) + n
        return y

    def re(self, x):
        """要素演算 (変調・LN・残差) の出力丸め。fp32 / scheme は丸めなし・bf16_fr は bf16。"""
        return self.r(x, self.pol.elem, "elem")

    # ---- 部品 ----
    def silu(self, x):
        if self.pol.elem == "bf16":
            return self.re(torch.nn.functional.silu(x))
        xd = x.double()
        return (xd * torch.sigmoid(xd)).to(torch.float32)      # exp を double で (K3)

    def gemm(self, a, w, out_kind, where="gemm_out"):
        """a [...,K] (入力型へ丸め済み) @ w[N,K]^T。FP32 累積・出力を out_kind へ丸める。"""
        return self.r(self._mm(a, w), out_kind, where)

    def _mm(self, a, w):
        """a @ w^T。gemm_acc="f64" (N_floor 変種) は float64 で累積してから FP32 へ戻す (丸め点はその後の r() で同じ)。"""
        if self.pol.gemm_acc == "f64":
            return torch.matmul(a.double(), w.double().t()).to(torch.float32)
        return torch.matmul(a, w.t())

    def layer_norm(self, x):
        """eps 1e-6・affine なし・2 パス分散 (外れ値 2.7e5 でも桁落ちしない)。"""
        x = x.to(torch.float32)
        mean = x.mean(-1, keepdim=True)
        xc = x - mean
        var = (xc * xc).mean(-1, keepdim=True)
        return self.re(xc * torch.rsqrt(var + self.dims.eps_ln))

    def modulation(self, emb, temb, W, i):
        """枝 i (1..3) の (lora_mid, shift, scale, gate)。shift/scale/gate は [B,1,C]。"""
        e = self.silu(self.re(emb))
        lora = self.re(self._mm(e, W[f"norm{i}.linear_1.weight"]))
        m = self.re(self._mm(lora, W[f"norm{i}.linear_2.weight"]))
        m = self.re(m + self.re(temb))                          # bf16_fr は temb も bf16 (L2)
        self.mod_m[i] = m                                       # P5 の「変調 [1,3C]」用
        shift, scale, gate = m.chunk(3, dim=-1)
        return lora, shift.unsqueeze(1), scale.unsqueeze(1), gate.unsqueeze(1)

    def modulate(self, x, shift, scale):
        """h = LN(x) * (1 + scale) + shift。bf16_fr は各 op を丸める。"""
        n = self.layer_norm(x)
        if self.pol.elem == "f32":
            return n * (1.0 + scale) + shift
        s1 = self.re(1.0 + scale)
        return self.re(self.re(n * s1) + shift)

    def rms_head(self, x, w, where="qk_norm_out"):
        """head 単位 RMSNorm (eps 1e-5)。x [B,H,S,Dh] (丸め済み)・w [Dh]。"""
        var = (x * x).mean(-1, keepdim=True)
        n = x * torch.rsqrt(var + self.dims.eps_qk)
        if self.pol.rms_double_round:
            n = self.r(n, self.pol.qknorm_weight, where + "_n")       # diffusers: 正規化値を重み型へ丸めてから重みを掛ける
            y = n * w
        else:
            y = n * w                                   # 1 式・FP32 のまま
        return self.r(y, self.pol.act, where) if self.pol.round_qknorm_out else y

    def rope(self, x, cos, sin, where="rope_out"):
        """x [B,H,S,Dh]・cos/sin [S,Dh] (FP32 表)。rotate_half = cat(-x[Dh/2:], x[:Dh/2]) (d <-> d+Dh/2)。"""
        h = x.shape[-1] // 2
        rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
        y = x * cos + rot * sin
        return self.r(y, self.pol.act, where)

    # ---- attention ----
    def _track(self, name, s):
        mx, mn = float(s.max()), float(s.min())
        o = self.logit.get(name)
        self.logit[name] = (mx, mn) if o is None else (max(o[0], mx), min(o[1], mn))

    def attention(self, q, k, v, name):
        if self.pol.attn == "online":
            return self._attn_online(q, k, v, name)
        return self._attn_exact(q, k, v, name)

    def _attn_exact(self, q, k, v, name):
        scale = 1.0 / math.sqrt(q.shape[-1])
        out = torch.empty_like(q)
        qc = self.dims.q_chunk
        kt = k.transpose(-1, -2)
        for s0 in range(0, q.shape[2], qc):
            sc = torch.matmul(q[:, :, s0:s0 + qc], kt) * scale
            self._track(name, sc)
            p = self.r(torch.softmax(sc, dim=-1), self.pol.p_round, f"{name}_P")
            out[:, :, s0:s0 + qc] = torch.matmul(p, v)
        return self.r(out, self.pol.act, f"{name}_pv")

    def _attn_online(self, q, k, v, name):
        """attention_fast.cu と同じ順のオンライン softmax (key 16 本タイル・P~ 未正規化・running max 基準)。"""
        scale = 1.0 / math.sqrt(q.shape[-1])
        b, h, s, d = q.shape
        sk, t = k.shape[2], self.dims.kv_tile
        m = torch.full((b, h, s, 1), -math.inf, dtype=torch.float32)
        l = torch.zeros((b, h, s, 1), dtype=torch.float32)
        acc = torch.zeros((b, h, s, d), dtype=torch.float32)
        for t0 in range(0, sk, t):
            sc = torch.matmul(q, k[:, :, t0:t0 + t].transpose(-1, -2)) * scale
            self._track(name, sc)
            m_new = torch.maximum(m, sc.amax(-1, keepdim=True))
            corr = torch.exp(m - m_new)                       # m = -inf -> 0
            p = torch.exp(sc - m_new)
            l = l * corr + p.sum(-1, keepdim=True)            # l は丸める前の P~ の FP32 和
            acc = acc * corr + torch.matmul(self.r(p, self.pol.p_round, f"{name}_P"), v[:, :, t0:t0 + t])
            m = m_new
        invl = torch.where(l > 0, 1.0 / l, torch.zeros_like(l))
        return self.r(acc * invl, self.pol.act, f"{name}_pv")

    # ---- 枝 ----
    def _split(self, x):
        b, s, c = x.shape
        return x.reshape(b, s, self.dims.heads, self.dims.head_dim).transpose(1, 2).contiguous()

    def _merge(self, x):
        b, h, s, d = x.shape
        return x.transpose(1, 2).reshape(b, s, h * d)

    def attn_branch(self, tag, h, ctx, W, cos, sin, rec):
        """tag = "attn1" (self・RoPE あり) | "attn2" (cross・RoPE なし)。h は枝入力 (変調後)・戻り y [B,S,C]。"""
        act = self.pol.act
        a = self.r(h, act, f"{tag}_in")
        src = a if tag == "attn1" else self.r(ctx, act, f"{tag}_ctx_in")
        q = self.gemm(a, W[f"{tag}.to_q.weight"], act, f"{tag}_q")
        k = self.gemm(src, W[f"{tag}.to_k.weight"], act, f"{tag}_k")
        v = self.gemm(src, W[f"{tag}.to_v.weight"], act, f"{tag}_v")
        rec[f"{tag}_q"], rec[f"{tag}_k"], rec[f"{tag}_v"] = q, k, v
        qn = self.rms_head(self._split(q), W[f"{tag}.norm_q.weight"], f"{tag}_q_norm")
        kn = self.rms_head(self._split(k), W[f"{tag}.norm_k.weight"], f"{tag}_k_norm")
        rec[f"{tag}_q_normed"], rec[f"{tag}_k_normed"] = qn, kn
        if tag == "attn1":
            qn, kn = self.rope(qn, cos, sin, f"{tag}_q_rope"), self.rope(kn, cos, sin, f"{tag}_k_rope")
            self.roped = {"q": qn, "k": kn}
        # attention への入力 q/k は必ず act 型 (scheme: FP16 = attention_fast の入力型)。attn2 (RoPE なし) や
        # round_qknorm_out=False のときもここで丸める。RoPE 後の値は既に丸め済みで idempotent。
        qn, kn = self.r(qn, act, f"{tag}_q_attn_in"), self.r(kn, act, f"{tag}_k_attn_in")
        pv = self._merge(self.attention(qn, kn, self._split(v), tag))
        rec[f"{tag}_pv"] = pv
        return self.gemm(pv, W[f"{tag}.to_out.0.weight"], self.pol.branch_out, f"{tag}_out_proj")

    def ff_branch(self, h, W, rec):
        act = self.pol.act
        a = self.r(h, act, "ff_in")
        u = self.gemm(a, W["ff.net.0.proj.weight"], act, "ff_up")
        rec["ff_pre_gelu"] = u
        g = self.r(torch.nn.functional.gelu(u), act, "ff_gelu_out")          # erf 版 (approximate="none")・FP32 計算
        return self.gemm(g, W["ff.net.2.weight"], self.pol.branch_out, "ff_down")

    def run_block(self, x, ctx, emb, temb, cos, sin, W, branch_inputs=None, only=None):
        """block を 1 つ回す。branch_inputs (dict 枝名 -> 残差入力) を渡すと isolated (枝ごとにその入力から開始)。

        戻り (x_out, rec)。rec は golden の中間量名 (norm{i}_{lora_mid,mod,gate}・attn{1,2}_{q,k,v,q_normed,k_normed,pv,out}・
        ff_pre_gelu・ff_out・in_hidden・out) の dict。isolated では out は x_out (最後の枝の出力) だが比較には使わない。
        """
        rec = {}
        x = self.re(x)
        rec["in_hidden"] = x
        for i, name in enumerate(BRANCHES, 1):
            if only is not None and name not in only:
                continue
            if branch_inputs is not None:
                x = self.re(branch_inputs[name])
            lora, shift, scale, gate = self.modulation(emb, temb, W, i)
            h = self.modulate(x, shift, scale)
            rec[f"norm{i}_lora_mid"], rec[f"norm{i}_mod"], rec[f"norm{i}_gate"] = lora, h, gate
            if name == "ff":
                y = self.ff_branch(h, W, rec)
            else:
                y = self.attn_branch(name, h, ctx, W, cos, sin, rec)
            rec[f"{name}_out"] = y
            if self.pol.fma_residual:
                # gated_residual_add.cu は fmaf(gate, y, x) = 積を丸めず 1 回だけ丸める。ここでは double 経由の近似: float32 同士の積は
                # double で正確 (24bit x 24bit < 53bit) だが、double の加算 -> float32 の 2 段丸めになるため、fmaf と最終 ulp で
                # ごくまれに (二重丸めのタイで) 異なりうる。厳密な fmaf 再現ではない。
                x = (x.double() + gate.double() * y.double()).to(torch.float32)
            else:
                # diffusers eager (golden FP32 / bf16 実走) は gate*y と加算の 2 回丸め
                x = self.re(x + self.re(gate * y))
        rec["out"] = x
        return x, rec


# ============================================================
# 重み (P2 の名前対応表 JSON 経由・遅延読み)
# ============================================================
class WeightStore:
    """on-disk safetensors を P2 の JSON (on-disk 名 -> diffusers 名) で引く。使った tensor の内容 sha256 を manifest に残す。"""

    def __init__(self, ckpt, name_map_json):
        from safetensors import safe_open
        with open(name_map_json, encoding="utf-8") as f:
            d = json.load(f)
        core = d.get("prefixes", {}).get("core", "core.")
        self.rel2disk, self.shape = {}, {}
        for ondisk, e in d["map"].items():
            dn = e["diffusers"]
            if not dn.startswith(core):
                continue                                         # llm_adapter 等は block 模擬の対象外
            if not e.get("bit_exact", False):
                raise ValueError(f"name map: bit_exact でない対応 {ondisk}")
            rel = dn[len(core):]
            self.rel2disk[rel] = ondisk
            self.shape[rel] = list(e["shape"])
        self._f = safe_open(ckpt, framework="pt")
        self.manifest = {}

    def get(self, rel):
        ondisk = self.rel2disk[rel]
        t = self._f.get_tensor(ondisk)
        if list(t.shape) != self.shape[rel]:
            raise ValueError(f"{rel}: 形状 {list(t.shape)} が name map {self.shape[rel]} と違う")
        if ondisk not in self.manifest:
            raw = t.contiguous().view(torch.int16).numpy().tobytes() if t.dtype == torch.bfloat16 else t.contiguous().numpy().tobytes()
            self.manifest[ondisk] = {"sha256": hashlib.sha256(raw).hexdigest(), "dtype": str(t.dtype), "shape": list(t.shape)}
        return t.to(torch.float32)                               # bf16 -> FP32 は厳密

    def block(self, b):
        """block b の重み {block 内相対名: FP32 tensor}。"""
        pre = f"{BLOCK_PREFIX}{b}."
        return {rel[len(pre):]: self.get(rel) for rel in self.rel2disk if rel.startswith(pre)}


# ============================================================
# golden との突き合わせ
# ============================================================
class LayoutMismatch(ValueError):
    pass


def align(sim_t, gold_np):
    """sim の tensor と golden (numpy) を同じ shape に揃えて 2D [N,last] float64 の組にする。戻り (a, ref, note)。

    shape 一致 > [B,H,S,Dh] vs [B,S,H,Dh] の転置 > 要素数一致の reshape (gate [B,1,C] vs [B,C] 等) の順。
    それ以外は LayoutMismatch (= head layout 等の構造不一致の兆候)。
    """
    gold = torch.from_numpy(np.ascontiguousarray(gold_np)).to(torch.float32)
    note = "exact"
    if tuple(gold.shape) != tuple(sim_t.shape):
        if sim_t.dim() == 4 and gold.dim() == 4 and tuple(gold.shape) == tuple(sim_t.transpose(1, 2).shape):
            sim_t, note = sim_t.transpose(1, 2), "transpose12"
        elif sim_t.dim() == 4 and gold.dim() == 3 and sim_t.numel() == gold.numel() \
                and tuple(gold.shape) == (sim_t.shape[0], sim_t.shape[2], sim_t.shape[1] * sim_t.shape[3]):
            sim_t, note = sim_t.transpose(1, 2).reshape(gold.shape), "merge_heads"
        elif sim_t.numel() == gold.numel() and gold.dim() <= 3 and sim_t.dim() <= 3:
            sim_t, note = sim_t.reshape(gold.shape), "reshape"
        else:
            raise LayoutMismatch(f"shape 不一致 sim={tuple(sim_t.shape)} golden={tuple(gold.shape)}")
    a = sim_t.detach().double().numpy()
    r = gold.double().numpy()
    return a.reshape(-1, a.shape[-1]), r.reshape(-1, r.shape[-1]), note


def _gkey(b, k):
    return f"dit_b{b}_{k}_f32"


def compare_rec(rec, g, b, skip=("in_hidden",)):
    """sim の rec と golden の FP32 中間量を比べる。戻り {key: {rel_l2, cos, max_abs, max_abs_over_max_ref, layout}} と missing。

    追加の派生量: delta (out - in_hidden)・{branch}_gy (gate*y・golden gate と golden y)。
    """
    res, missing = {}, []
    for k, t in rec.items():
        if k in skip:
            continue
        key = _gkey(b, k)
        if not g.has(key):
            missing.append(k)
            continue
        try:
            a, ref, note = align(t, g.get(key))
        except LayoutMismatch as e:
            res[k] = {"layout_error": str(e), "rel_l2": float("inf")}
            continue
        m = R.metrics(a, ref)
        res[k] = {"rel_l2": m["rel_l2"], "cos": m["cos"], "max_abs": m["max_abs"],
                  "max_abs_over_max_ref": m["max_abs_over_max_ref"], "layout": note}
    if "out" in rec and "out" not in skip and g.has(_gkey(b, "in_hidden")) and g.has(_gkey(b, "out")):
        s0 = rec["in_hidden"].double().numpy()[0] if rec["in_hidden"].shape[0] == 1 else None
        if s0 is not None:
            d_sim = rec["out"].double().numpy()[0] - s0
            d_ref = R.as_sc(g.get(_gkey(b, "out")), "out") - R.as_sc(g.get(_gkey(b, "in_hidden")), "in")
            res["delta"] = {"rel_l2": R.rel_l2(d_sim, d_ref), "cos": R.cos_sim(d_sim, d_ref)}
    return res, missing


def isolated_inputs(g, b):
    """FP32 golden から枝ごとの残差入力 {枝名: [1,S,C] FP32 tensor} を作る (float64 で足して FP32 へ)。"""
    x = R.as_sc(g.get(_gkey(b, "in_hidden")), "in_hidden")
    ins = {"attn1": x.copy()}
    for name, gate_key, nxt in (("attn1", "norm1_gate", "attn2"), ("attn2", "norm2_gate", "ff")):
        y = R.as_sc(g.get(_gkey(b, f"{name}_out")), f"{name}_out")
        gt = R.as_gate(g.get(_gkey(b, gate_key)), x.shape[0], x.shape[1], gate_key)
        x = x + gt * y
        ins[nxt] = x.copy()
    return {k: torch.from_numpy(v.astype(np.float32)).unsqueeze(0) for k, v in ins.items()}


def branch_metrics(rec, g, b, mask):
    """枝ごとの誤差 (P1 の tfbf16 枝表と同じ定義): y / gy_fp32_gate (golden gate × sim y) / gy_own_gate (sim gate × sim y)。

    群 all / massive / non_massive。戻り {枝: {群: {y, gy_fp32_gate, gy_own_gate (各 metrics)}}}。
    """
    groups = {"all": None, "massive": mask, "non_massive": ~mask}
    out = {}
    for i, name in enumerate(BRANCHES, 1):
        if f"{name}_out" not in rec:
            continue
        y_ref = R.as_sc(g.get(_gkey(b, f"{name}_out")), name)
        s, c = y_ref.shape
        g_ref = R.as_gate(g.get(_gkey(b, f"norm{i}_gate")), s, c)
        y = rec[f"{name}_out"].double().numpy()[0]
        g_sim = rec[f"norm{i}_gate"].double().numpy()[0]
        out[name] = {}
        for gn, m in groups.items():
            out[name][gn] = {"y": R.metrics(y, y_ref, m),
                             "gy_fp32_gate": R.metrics(g_ref * y, g_ref * y_ref, m),
                             "gy_own_gate": R.metrics(g_sim * y, g_ref * y_ref, m)}
    return out


# ============================================================
# 判定 (純関数)
# ============================================================
REC_KEYS = tuple([f"norm{i}_{k}" for i in (1, 2, 3) for k in ("lora_mid", "mod", "gate")]
                 + [f"{t}_{k}" for t in ("attn1", "attn2") for k in ("q", "k", "v", "q_normed", "k_normed", "pv", "out")]
                 + ["ff_pre_gelu", "ff_out"])
EXPECTED_CHAINED = frozenset(REC_KEYS) | {"out", "delta"}        # ① で必須の golden 突合量 (chained)
EXPECTED_ISOLATED = frozenset(REC_KEYS)                          # isolated は枝入力から始めるので out / delta は無い
P4_STOP_RATIO = 0.5                                              # P4: 重み往復だけの誤差 >= scheme 誤差 x 0.5 で止める


def judge_fidelity(max_rel):
    """① fp32 vs golden の全中間量 rel_l2 の最大 → PASS (<=1e-5) / HOLD (<=1e-3) / STOP (>1e-3 または非有限)。"""
    if not math.isfinite(max_rel) or max_rel > FID_STOP:
        return "STOP"
    return "PASS" if max_rel <= FID_PASS else "HOLD"


def check_manifests(ruler_manifest, sim_manifest):
    """P1 (ruler.json) と sim が読んだ golden tensor の内容 sha256 を共通キーで照合する (別 golden / 再ダンプの取り違え検出)。

    戻り {"common": 共通キー数, "mismatch": [key...], "status": "ok"|"mismatch"|"no_common"|"no_ruler_manifest"}。
    """
    if not ruler_manifest:
        return {"common": 0, "mismatch": [], "status": "no_ruler_manifest"}
    common = sorted(set(ruler_manifest) & set(sim_manifest))
    bad = [k for k in common if ruler_manifest[k]["sha256"] != sim_manifest[k]["sha256"]]
    status = "mismatch" if bad else ("ok" if common else "no_common")
    return {"common": len(common), "mismatch": bad, "status": status}


def judge(max_rel_fp32, scheme_rel, ruler_rel, input_modes=INPUT_MODES, expected_keys=None, scheme_nonfinite=None,
          fid_missing=(), manifest_check=None, massive_blocks=(), scheme_rel_massive=None, ruler_massive=None,
          extra_incomplete=()):
    """P3 の合否。

    max_rel_fp32: ① の最大 rel_l2。
    scheme_rel[mode][input][(b, branch)] = 群 all の gy_fp32_gate rel_l2 (mode in SCHEME_MODES)。
    ruler_rel[(b, branch)] = P1 の tfbf16 枝の gy_fp32_gate rel_l2 (群 all)。
    expected_keys: 必須の (block, 枝) 集合 (run は {走らせた block} x BRANCHES)。None なら ruler_rel のキー。ruler_rel のキー集合と
        一致しない (空・不足・過剰) ときは物差しが不完全として INCOMPLETE (空集合を all([]) で PASS にしない)。
    scheme_nonfinite[mode][input][block] = FP16 丸めで出た非有限要素数。> 0 ならその (mode, block) の枝は不合格 (M2)。
    fid_missing: ① で必須の golden 突合量のうち欠けた (または比較できない) もの。あれば INCOMPLETE (M1)。
    manifest_check: check_manifests の結果。mismatch は STOP・no_common / no_ruler_manifest は INCOMPLETE (H2)。
    massive_blocks: FP32 in_hidden に massive token がある block (n_massive > 0)。その block の枝は群 massive の gy_fp32_gate rel_l2
        (scheme_rel_massive[mode][input][(b, 枝)]) も P1 の massive 群の物差し (ruler_massive[(b, 枝)]) 以下であることを要求する
        (2026-10-30 ユーザー決裁)。物差し側に massive 群の値が無い枝があれば INCOMPLETE。non_massive 群は判定に使わない (表示のみ)。
    枝が「scheme を満たす」 = 判定対象の全 input_modes で 群 all の sim_rel <= ruler_rel (massive block は群 massive も) かつ非有限なし。
    ② 戻り: PASS = 両案が全枝で満たす / STOP = 両案とも満たさない枝がある / PARTIAL = それ以外 / n/a = 物差しが空。
    overall: STOP > INCOMPLETE > (①②とも PASS なら PASS・それ以外 HOLD)。
    枝出力 FP16/FP32 の推奨は出さない (2026-10-30 ユーザー決裁: 数値提示のみ・選ぶのはユーザー)。事実ラベル `branch_label`:
      both_all_pass (両案とも全枝 PASS) / only_f16out_all_pass / only_f32out_all_pass (片方の案だけが全枝 PASS) /
      split_no_single_scheme (各枝はどちらかで満たすが全枝を満たす案が無い) / branch_fails_both (両案とも満たさない枝がある) / none。
    """
    c1 = judge_fidelity(max_rel_fp32)
    expected = set(expected_keys) if expected_keys is not None else set(ruler_rel)
    incomplete = []
    if not ruler_rel or set(ruler_rel) != expected:
        incomplete.append({"reason": "ruler_keys_mismatch", "missing": sorted(f"b{k[0]}/{k[1]}" for k in expected - set(ruler_rel)),
                           "extra": sorted(f"b{k[0]}/{k[1]}" for k in set(ruler_rel) - expected)})
    if fid_missing:
        incomplete.append({"reason": "fidelity_keys_missing", "missing": list(fid_missing)})
    incomplete.extend(extra_incomplete)          # run が検出した入力の不整合 (block 集合・massive 定数/添字・P4 モード不足・smoke 等)
    stops = []
    if manifest_check is not None:
        if manifest_check["status"] == "mismatch":
            stops.append({"reason": "golden_manifest_mismatch", "keys": manifest_check["mismatch"][:20]})
        elif manifest_check["status"] != "ok":
            incomplete.append({"reason": f"golden_manifest_{manifest_check['status']}"})
    nf = scheme_nonfinite or {}
    sm_rel, r_m = scheme_rel_massive or {}, ruler_massive or {}
    mblocks = set(massive_blocks)
    miss_m = sorted(f"b{b}/{n}" for (b, n) in expected if b in mblocks and r_m.get((b, n)) is None)
    if miss_m:
        incomplete.append({"reason": "ruler_massive_missing", "missing": miss_m})
    branches = sorted(set(ruler_rel) & expected)        # 過剰キーは判定対象外 (INCOMPLETE 側で報告済み)
    ok = {m: {} for m in SCHEME_MODES}
    for m in SCHEME_MODES:
        for key in branches:
            vals = []
            for inp in input_modes:
                v = scheme_rel.get(m, {}).get(inp, {}).get(key)
                clean = nf.get(m, {}).get(inp, {}).get(key[0], 0) == 0
                good = v is not None and math.isfinite(v) and v <= ruler_rel[key] and clean
                rm = r_m.get(key)
                if key[0] in mblocks and rm is not None:                # massive block は群 massive も判定する (物差し欠落は INCOMPLETE で報告済み)
                    vm = sm_rel.get(m, {}).get(inp, {}).get(key)
                    good = good and vm is not None and math.isfinite(vm) and vm <= rm
                vals.append(good)
            ok[m][key] = bool(vals) and all(vals)
    neither = [k for k in branches if not any(ok[m][k] for m in SCHEME_MODES)]
    all_ok = {m: bool(branches) and all(ok[m][k] for k in branches) for m in SCHEME_MODES}
    if not branches:
        c2 = "n/a"
    elif neither:
        c2 = "STOP"
    elif all(all_ok.values()):
        c2 = "PASS"
    else:
        c2 = "PARTIAL"
    if c1 == "STOP" or c2 == "STOP":
        stops.append({"reason": "fidelity" if c1 == "STOP" else "no_scheme_satisfies_branch"})
    if stops:
        overall = "STOP"
    elif incomplete:
        overall = "INCOMPLETE"
    elif c1 == "PASS" and c2 == "PASS":
        overall = "PASS"
    else:
        overall = "HOLD"
    if not branches:
        label = "none"
    elif all(all_ok.values()):
        label = "both_all_pass"
    elif all_ok["scheme_f16out"]:
        label = "only_f16out_all_pass"
    elif all_ok["scheme_f32out"]:
        label = "only_f32out_all_pass"
    elif not neither:
        label = "split_no_single_scheme"
    else:
        label = "branch_fails_both"
    return {"c1": c1, "c2": c2, "overall": overall, "stops": stops, "incomplete": incomplete,
            "branch_ok": {m: {f"b{k[0]}/{k[1]}": v for k, v in ok[m].items()} for m in ok},
            "neither_ok": [f"b{k[0]}/{k[1]}" for k in neither], "all_ok": all_ok,
            "branch_label": label}


def judge_p4(wrt_rel, scheme_rel, input_modes=INPUT_MODES, ratio=P4_STOP_RATIO, *, fid_verdict):
    """P4: 重み往復だけの誤差が scheme の誤差の半分以上の枝を列挙する。

    wrt_rel[wrt_mode][input][(b, 枝)] = 往復重みの fp32 計算 sim の gy (= golden gate x y) と、**同じ入力モードの fp32 sim の gy** との
        rel_l2 (= 重み往復だけの誤差。golden と比べると CPU/CUDA の FP32 差が混ざるので使わない)。
    scheme_rel[mode][input][(b, 枝)] = scheme の gy の golden に対する rel_l2 (群 all・P3 ② と同じ量)。
    比は input_modes の最大。flagged = 比 >= ratio (非有限も)。
    verdict_f16out / verdict_f32out = 往復集合 ② (fp32_wrt_f16path = §5 計画の FP16 経路の重み) がその scheme で flagged なら STOP
    (重み方式をユーザーへ)・無ければ PASS。verdict = どちらかが STOP なら STOP。集合 ① ③ は参考 (verdict に入れない)。
    fid_verdict: P3 ① の判定。"PASS" 以外 (fp32 を走らせていない "n/a" を含む) では P4 を判定せず INCOMPLETE
    (fp32 sim が golden と合っていない状態で往復誤差を語れないため)。比の表は参考のために出す。
    注: 「対象集合を f16path (②) とし、どちらかの scheme で超えたら STOP」は計画文から一意に決まらない開発機側の解釈
    (Opus レビューで妥当と評価済み・2026-10-30)。数値 (全集合 x 全 scheme の比) は全て出力するので、解釈が変わっても再走は不要。
    """
    sets, have = {}, False
    for wm in P4_MODES:
        sets[wm] = {}
        for sm in SCHEME_MODES:
            ratios, flagged = {}, []
            keys = sorted(scheme_rel.get(sm, {}).get(input_modes[0], {}))
            for key in keys:
                worst = 0.0
                for inp in input_modes:
                    w = wrt_rel.get(wm, {}).get(inp, {}).get(key)
                    sc = scheme_rel.get(sm, {}).get(inp, {}).get(key)
                    if w is None or sc is None or not math.isfinite(w) or not math.isfinite(sc):
                        r = float("inf")
                    elif sc == 0.0:
                        r = 0.0 if w == 0.0 else float("inf")
                    else:
                        r = w / sc
                    worst = max(worst, r)
                have = True
                ratios[f"b{key[0]}/{key[1]}"] = worst
                if worst >= ratio:
                    flagged.append(f"b{key[0]}/{key[1]}")
            sets[wm][sm] = {"ratios": ratios, "flagged": flagged}
    out = {"stop_ratio": ratio, "sets": sets, "fid_verdict": fid_verdict}
    if not have or fid_verdict != "PASS":
        out.update(verdict="INCOMPLETE", verdict_f16out="INCOMPLETE", verdict_f32out="INCOMPLETE",
                   reason=("no_data" if not have else f"fidelity_{fid_verdict}"))
        return out
    v16 = "STOP" if sets["fp32_wrt_f16path"]["scheme_f16out"]["flagged"] else "PASS"
    v32 = "STOP" if sets["fp32_wrt_f16path"]["scheme_f32out"]["flagged"] else "PASS"
    out.update(verdict_f16out=v16, verdict_f32out=v32, verdict="STOP" if "STOP" in (v16, v32) else "PASS")
    return out


def ruler_from_blocks(blocks):
    """P1 の analyze_block 結果 (または ruler.json の blocks) → {(block, 枝): gy_fp32_gate rel_l2 (群 all)}。tfbf16 が無い block は除外。"""
    out = {}
    for r in blocks:
        tf = r.get("tfbf16")
        if not tf:
            continue
        for n in BRANCHES:
            out[(r["block"], n)] = tf["branches"]["all"][n]["gy_fp32_gate"]["rel_l2"]
    return out


def verdict_origin(rep):
    """txt 先頭行用: 判定とその出所 (STOP / INCOMPLETE の理由) を 1 行で。"""
    v = rep["verdict"]
    ov = v["overall"]
    parts = []
    for st in v.get("stops", []):
        keys = st.get("keys")
        parts.append(st["reason"] + (f"({', '.join(map(str, keys[:3]))})" if keys else ""))
    p4 = rep.get("p4") or {}
    if p4.get("verdict") == "STOP":
        parts.append("p4_weight_roundtrip")
    if ov == "INCOMPLETE":
        parts += [x["reason"] for x in v.get("incomplete", [])]
        if v.get("note"):
            parts.append(v["note"])
    if p4.get("verdict") == "INCOMPLETE":
        parts.append("p4:" + p4.get("reason", "incomplete"))
    if ov == "HOLD":
        parts.append(f"c1={v.get('c1')} c2={v.get('c2')}")
    head = f"判定 {ov}"
    if rep.get("smoke"):
        head = "SMOKE 実走 (合否ではない) / " + head
    if rep.get("input_invalid"):
        head += " [入力不正: 計算前に停止]"
    return head + (" の出所: " + "; ".join(parts) if parts else "")


def exit_code(report):
    """0 PASS / 1 STOP (P3・P4 どちらか) / 2 HOLD / 4 INCOMPLETE / 5 PASS だが logit 照合が不一致・欠落 (判定とは別の警告) /
    6 入力不正 (golden manifest の sha256 不一致 = P1 と別の golden / 再ダンプ・計算前に停止)。例外終了は main が 3 を返す。"""
    v = report["verdict"]
    if report.get("input_invalid") or any(st.get("reason") == "golden_manifest_mismatch" for st in v.get("stops", [])):
        return 6
    p4 = report.get("p4", {}).get("verdict")
    ov = v["overall"]
    if ov == "STOP" or p4 == "STOP":
        return 1
    if ov == "INCOMPLETE" or p4 == "INCOMPLETE":
        return 4
    if ov == "HOLD":
        return 2
    if report.get("logit_check_b25_attn1", {}).get("status") in ("mismatch", "missing_offline", "missing_sim"):
        return 5
    return 0


# ============================================================
# P5: A2-2 用 slim golden
# ============================================================
SLIM_SUBPATH = ("models", "anima", "golden_a2_slim")
SLIM_NOTE = ("golden_extract = 元 golden の tensor そのもの (抜粋・sha256 一致検証済み)。golden_derived = golden FP32 から本スクリプトが計算した値。"
             "sim_derived = 本スクリプトの模擬 (scheme/fp32 の予測値) であって『正解』ではない。正解は golden_extract の FP32 値。")


def read_capture_phase(meta_path):
    """golden の meta (JSON) から捕捉の種別を読む。戻り (phase, source)。phase = "cond" | "uncond"。

    meta に `capture_phase` (または args.capture_phase) があればそれ (source="meta")。meta 無し・キー無し (= 旧 golden) は
    "cond" (source="default")。不正値は ValueError。uncond golden なのに meta を渡し忘れると slim の出力先ガードで止まる。
    """
    if not meta_path:
        return "cond", "default_no_meta"
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    ph = meta.get("capture_phase", (meta.get("args") or {}).get("capture_phase"))
    if ph is None:
        return "cond", "default_key_absent"
    if ph not in ("cond", "uncond"):
        raise ValueError(f"meta の capture_phase が不正: {ph!r}")
    return ph, "meta"


def _meta_fields(meta_path):
    """meta から (capture_phase|None, io_sha256|None)。meta 無しは (None, None)。"""
    if not meta_path:
        return None, None
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    ph = meta.get("capture_phase", (meta.get("args") or {}).get("capture_phase"))
    if ph is not None and ph not in ("cond", "uncond"):
        raise ValueError(f"meta の capture_phase が不正: {ph!r}")
    return ph, meta.get("io_sha256")


def detect_capture_phase_from_golden(g):
    """golden 自体から捕捉種別を判定する。戻り (phase|None, 理由)。

    dit_b0_in_ctx_f32 が pos_adapter_out_512_f32 と bit 一致 -> cond / neg_adapter_out_512_f32 と bit 一致 -> uncond。
    両方一致 (pos == neg)・どちらとも不一致・キー欠落は判定不能 (None)。
    """
    if not g.has("dit_b0_in_ctx_f32"):
        return None, "dit_b0_in_ctx_f32 が golden に無い"
    ctx = g.get("dit_b0_in_ctx_f32")
    hits = []
    for ph, key in (("cond", "pos_adapter_out_512_f32"), ("uncond", "neg_adapter_out_512_f32")):
        if g.has(key):
            a = g.get(key)
            if a.shape == ctx.shape and np.array_equal(a, ctx):
                hits.append(ph)
    if len(hits) == 1:
        return hits[0], "dit_b0_in_ctx == " + ("pos" if hits[0] == "cond" else "neg") + "_adapter_out_512"
    return None, ("pos/neg の両方と一致 (判定不能)" if hits else "pos/neg_adapter_out_512 のどちらとも一致しない (または無い)")


def resolve_capture_phase(g, golden_path, meta_path):
    """捕捉種別の確定。戻り (phase|None, source, err|None)。

    golden 自体の判定が正 (meta が無くても決まる)。meta の capture_phase が golden 判定と食い違えば err
    (reason=capture_phase_meta_golden_mismatch)・判定不能は err (capture_phase_undetermined)。
    meta に io_sha256 があれば golden ファイルの sha256 と照合し、不一致は err (meta_io_sha256_mismatch)。
    err があれば呼び出し側は計算前に停止する (exit 6)。
    """
    mph, io_sha = _meta_fields(meta_path)
    gph, why = detect_capture_phase_from_golden(g)
    if gph is None:
        return None, "undetermined", {"reason": "capture_phase_undetermined", "detail": why}
    if mph is not None and mph != gph:
        return gph, "mismatch", {"reason": "capture_phase_meta_golden_mismatch", "meta": mph, "golden": gph, "detail": why}
    if io_sha:
        want = io_sha.get(os.path.basename(golden_path)) if isinstance(io_sha, dict) else io_sha
        have = _file_sha(golden_path)
        if want != have:
            return gph, "io_sha_mismatch", {"reason": "meta_io_sha256_mismatch", "meta": want, "golden_file": have}
    return gph, ("meta+golden" if mph is not None else "golden"), None


def check_slim_dir(path, repo_root=None, capture_phase="cond"):
    """export 先が <repo>/models/anima/golden_a2_slim 配下であることを要求する (研究機 gitignore 下のみ)。

    capture_phase="uncond" は <slim>/uncond/ 配下のみ・"cond" は uncond/ 配下に出さない (cond 側の既定の挙動は不変)。
    """
    root = repo_root or os.path.dirname(HERE)
    allowed = os.path.abspath(os.path.join(root, *SLIM_SUBPATH))
    unc = os.path.join(allowed, "uncond")
    p = os.path.abspath(path)

    def _inside(base):
        try:
            return os.path.commonpath([p, base]) == base
        except ValueError:                   # 別ドライブ
            return False
    if not _inside(allowed):
        raise ValueError(f"--export-slim は {allowed} 配下のみ (指定: {p})")
    if capture_phase == "uncond" and not _inside(unc):
        raise ValueError(f"uncond の golden の slim は {unc} 配下のみ (指定: {p})")
    if capture_phase == "cond" and _inside(unc):
        raise ValueError(f"cond の golden の slim を uncond/ に出さない (meta の capture_phase が cond: {p})。--meta を確認")
    return p


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _axes_of_golden_head(note):
    return {"exact": "B,H,S,Dh", "transpose12": "B,S,H,Dh"}.get(note, f"({note})")


def export_slim_block(g, b, derived, outdir, layout_notes=None, overwrite=False, capture_phase=None):
    """block b の slim golden を outdir/block{b}.safetensors に書き、検証して manifest エントリを返す。

    derived: {"golden_derived": {name: ndarray}, "sim_derived": {name: ndarray}}。
    golden_extract は元 golden から読んだ sha256 と書き出し後に読み戻した sha256 の一致を検証する (不一致は例外)。
    layout_notes: {golden キー: align() の note} (q_normed/k_normed の golden 側 head layout 判定結果)。manifest の layout 欄に入る。
    既存の block{b}.safetensors は overwrite=False なら FileExistsError (黙って上書きしない)。
    """
    from safetensors import safe_open
    from safetensors.numpy import save_file
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"block{b}.safetensors")
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"slim の既存ファイルを上書きしない: {path} (--slim-overwrite で明示)")
    tensors, layer = {}, {}
    names = [_gkey(b, k) for k in ("in_hidden", "in_ctx", *REC_KEYS, "out")] + \
            ["dit_temb_f32", "dit_embedded_timestep_f32", "dit_rope_cos_f32", "dit_rope_sin_f32"]
    for n in names:
        if g.has(n):
            tensors[n] = np.ascontiguousarray(g.get(n))
            layer[n] = "golden_extract"
    for lay in ("golden_derived", "sim_derived"):
        for n, a in derived.get(lay, {}).items():
            tensors[n] = np.ascontiguousarray(a, dtype=np.float32)
            layer[n] = lay
    md = {"note": SLIM_NOTE, "block": str(b)}
    if capture_phase:
        md["capture_phase"] = capture_phase
    save_file(tensors, path, metadata=md)
    entries = {}
    with safe_open(path, framework="np") as f:
        for n in tensors:
            back = f.get_tensor(n)
            sha = _sha(back)
            if layer[n] == "golden_extract" and sha != g.manifest[n]["sha256"]:
                raise RuntimeError(f"slim 抜粋層が元 golden と不一致: {n}")
            entries[n] = {"sha256": sha, "dtype": str(back.dtype), "shape": list(back.shape), "layer": layer[n]}
            if layer[n] == "golden_extract" and (n.endswith("_q_normed_f32") or n.endswith("_k_normed_f32")):
                entries[n]["layout"] = _axes_of_golden_head((layout_notes or {}).get(n, "unknown"))
            elif n.endswith("_roped"):
                entries[n]["layout"] = "B,H,S,Dh (head 分割後・RoPE 後・attention 入力の丸め前後で同値)"
    return {"file": f"block{b}.safetensors", "tensors": entries}


def _git_head():
    try:
        r = subprocess.run(["git", "-C", os.path.dirname(HERE), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================
# N_floor (A2-2 U0): 加算順だけを変えた模擬どうしの差 = C++ の累積順差で説明できる下限
# ============================================================
NFLOOR_SCHEMA = "anima_nfloor_v1"
NFLOOR_VARIANT = "gemm_f64_accumulate"
NFLOOR_VARIANT_DESC = ("線形層 GEMM (q/k/v/out_proj/ff up・down と変調の linear_1/2 の matmul) の累積を float64 で行ってから丸める 1 種。"
                       "attention カーネル内 (QK^T・PV) の累積は変えない。丸め点・入力型・重みは現行模擬と同じ。"
                       "2026-10-30 に値を見る前に固定した (選び直し禁止・別変種を試して小さい方を採ることはしない)。")


def _nfloor_policy(mode):
    return dataclasses.replace(POLICIES[mode], name=mode + "_nfloor", gemm_acc="f64")


def measure_nfloor(g, store, blocks, dims=Dims(), input_modes=INPUT_MODES):
    """block x 枝 x scheme x 入力 の N_floor と、scheme x block の chained delta の N_floor を測る。

    nfloor[b][枝][scheme][入力] = rel_l2(gate_ref*y_変種, gate_ref*y_現行)   (群 all・gate_ref = golden の gate)
    nfloor_delta[b][scheme]     = rel_l2(delta_変種, delta_現行)               (chained のみ・delta = out - in_hidden)
    戻り (nfloor, nfloor_delta)。キーは文字列 (JSON 用)。
    """
    cos = torch.from_numpy(np.ascontiguousarray(g.get("dit_rope_cos_f32"))).to(torch.float32).reshape(-1, dims.head_dim)
    sin = torch.from_numpy(np.ascontiguousarray(g.get("dit_rope_sin_f32"))).to(torch.float32).reshape(-1, dims.head_dim)
    emb = torch.from_numpy(np.ascontiguousarray(g.get("dit_embedded_timestep_f32"))).to(torch.float32).reshape(1, -1)
    temb = torch.from_numpy(np.ascontiguousarray(g.get("dit_temb_f32"))).to(torch.float32).reshape(1, -1)
    nf, nfd = {}, {}
    for b in blocks:
        raw = store.block(b)
        x_in = torch.from_numpy(R.as_sc(g.get(_gkey(b, "in_hidden")), "in_hidden").astype(np.float32)).unsqueeze(0)
        ctx = torch.from_numpy(np.ascontiguousarray(g.get(_gkey(b, "in_ctx")))).to(torch.float32)
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0)
        iso = isolated_inputs(g, b)
        s_, c_ = x_in.shape[1], x_in.shape[2]
        gref = {n: R.as_gate(g.get(_gkey(b, f"norm{i}_gate")), s_, c_) for i, n in enumerate(BRANCHES, 1)}
        nf[str(b)] = {n: {m: {} for m in SCHEME_MODES} for n in BRANCHES}
        nfd[str(b)] = {}
        for mode in SCHEME_MODES:
            pol, polv = POLICIES[mode], _nfloor_policy(mode)
            W = prepare_weights(raw, pol)                             # 重みは両変種で同一 (FP16 丸め済み)
            for inp in input_modes:
                outs = {}
                for tag, pl in (("cur", pol), ("var", polv)):
                    with torch.no_grad():
                        xo, rec = Sim(pl, dims).run_block(x_in, ctx, emb, temb, cos, sin, W, branch_inputs=(iso if inp == "isolated" else None))
                    outs[tag] = (xo, rec)
                for n in BRANCHES:
                    yc = outs["cur"][1][f"{n}_out"].double().numpy()[0]
                    yv = outs["var"][1][f"{n}_out"].double().numpy()[0]
                    nf[str(b)][n][mode][inp] = R.rel_l2(gref[n] * yv, gref[n] * yc)
                if inp == "chained":
                    x0 = x_in.double().numpy()[0]
                    dc = outs["cur"][0].double().numpy()[0] - x0
                    dv = outs["var"][0].double().numpy()[0] - x0
                    nfd[str(b)][mode] = R.rel_l2(dv, dc)
            del W
    return nf, nfd


def run_nfloor(golden_path, store, out_path, blocks=None, ruler_json=None, meta_path=None, dims=Dims(), overwrite=False,
               input_modes=INPUT_MODES):
    """N_floor を測って out_path (ruler とは別の JSON) に書く。戻り (json dict, exit_code)。exit は 0 / 6 (ruler.json の manifest と不一致)。

    出力 JSON スキーマ (anima_nfloor_v1・C++ ハーネスが env DOLLAMA_ANIMA_NFLOOR / DOLLAMA_ANIMA_NFLOOR_U で読む):
      schema, variant, variant_description, capture_phase ("cond"|"uncond"), capture_phase_source,
      golden (パス), golden_manifest {golden キー: {sha256, dtype, shape}} (ruler.json / slim の manifest と同じ形・突き合わせ用),
      ruler_json_sha256 (指定時のみ・無ければ null), script_sha256, head, input_modes, schemes, blocks,
      quantity {nfloor, nfloor_delta の定義文},
      nfloor {"<block>": {"<attn1|attn2|ff>": {"<scheme_f16out|scheme_f32out>": {"<chained|isolated>": float}}}},
      nfloor_delta {"<block>": {"<scheme>": float}} (chained のみ),
      max {nfloor, nfloor_delta} (全要素の最大)。
    """
    if os.path.exists(out_path) and not overwrite:
        raise FileExistsError(f"N_floor json の既存ファイルを上書きしない: {out_path} (--nfloor-overwrite で明示)")
    g = R.Golden(golden_path)
    phase, src, perr = resolve_capture_phase(g, golden_path, meta_path)
    if perr:
        print(f"[nfloor] 捕捉種別を確定できない: {perr}: N_floor を書かない")
        return {"input_invalid": perr}, 6
    bl = blocks if blocks else R.detect_blocks(g.keys())
    if not bl:
        raise SystemExit("[nfloor] FAIL: in_hidden/out の揃う block が golden に無い")
    ruler_sha = None
    if ruler_json:
        with open(ruler_json, encoding="utf-8") as f:
            rj = json.load(f)
        for k in (rj.get("manifest") or {}):
            if g.has(k):
                g.get(k)
        mc = check_manifests(rj.get("manifest"), g.manifest)
        ruler_sha = _file_sha(ruler_json)
        if mc["status"] != "ok":
            print(f"[nfloor] golden と ruler.json の manifest 照合 {mc['status']} ({mc['mismatch'][:5]}): N_floor を書かない")
            return {"manifest_check": mc}, 6
    nf, nfd = measure_nfloor(g, store, bl, dims, input_modes)
    flat = [v for b in nf.values() for n in b.values() for m in n.values() for v in m.values()]
    out = {"schema": NFLOOR_SCHEMA, "variant": NFLOOR_VARIANT, "variant_description": NFLOOR_VARIANT_DESC,
           "capture_phase": phase, "capture_phase_source": src, "golden": golden_path, "golden_manifest": g.manifest,
           "ruler_json_sha256": ruler_sha, "script_sha256": _file_sha(os.path.abspath(__file__)), "head": _git_head(),
           "input_modes": list(input_modes), "schemes": list(SCHEME_MODES), "blocks": [int(b) for b in bl],
           "quantity": {"nfloor": "rel_l2(gate_ref*y_variant, gate_ref*y_current) 群 all。gate_ref = golden の gate。y = 枝出力 (to_out / ff down の出力)",
                        "nfloor_delta": "rel_l2(delta_variant, delta_current)。delta = out - in_hidden (chained)"},
           "nfloor": nf, "nfloor_delta": nfd,
           "max": {"nfloor": max(flat), "nfloor_delta": max(v for b in nfd.values() for v in b.values())}}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(f"[nfloor] {out_path}: max nfloor={out['max']['nfloor']:.3e} nfloor_delta={out['max']['nfloor_delta']:.3e} (phase={phase})")
    return out, 0


# ============================================================
# 実走
# ============================================================
def _fmt(x):
    return f"{x:.3e}" if isinstance(x, float) else str(x)


def _logit_check(bl, rj, report_blocks, modes, input_modes):
    if 25 not in bl:
        return {"status": "not_applicable"}
    off = (rj.get("logit_b25_attn1") or {})
    if off.get("max") is None:
        return {"status": "missing_offline"}
    sim_l = None
    if "fp32" in modes and "chained" in input_modes:
        for e in report_blocks:
            if e["block"] == 25:
                sim_l = e["modes"]["fp32"]["chained"].get("logit", {}).get("attn1")
    if not sim_l:
        return {"status": "missing_sim"}
    tol = R.LOGIT_MATCH_RTOL * abs(off["max"])
    ok = abs(sim_l["max"] - off["max"]) <= tol
    return {"status": "match" if ok else "mismatch", "sim_max": sim_l["max"], "sim_min": sim_l["min"],
            "offline_max": off["max"], "offline_min": off.get("min")}


def _early_invalid(base, out_dir, stop, text, extra=None):
    """入力不正 (golden manifest 不一致・捕捉種別の判定不能/食い違い・meta の io sha 不一致)。計算せずに書いて返す (exit 6)。"""
    rep = dict(base)
    rep.update(blocks=[], input_invalid=True, verdict={"overall": "STOP", "c1": "n/a", "stops": [stop], "incomplete": []})
    rep.update(extra or {})
    rep["exit_code"] = exit_code(rep)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "block_sim.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    txt = verdict_origin(rep) + "\n" + text
    with open(os.path.join(out_dir, "block_sim.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    return rep


def _early_stop(base, out_dir, mc):
    """golden manifest が P1 と不一致 = 別の golden / 再ダンプ。計算せずに書いて返す (exit 6)。"""
    return _early_invalid(base, out_dir, {"reason": "golden_manifest_mismatch", "keys": mc["mismatch"][:20]},
                          f"golden と P1 ruler.json の manifest が {len(mc['mismatch'])} 件不一致 (共通 {mc['common']} 件): {mc['mismatch'][:10]}",
                          {"manifest_check": mc})


def run(golden_path, store, out_dir, blocks=None, modes=ALL_MODES + P4_MODES, input_modes=INPUT_MODES,
        ruler_json=None, dims=Dims(), export_slim=None, slim_root=None, smoke=False, slim_overwrite=False, meta_path=None):
    """実走。smoke=True は block 部分集合・モード不足を承知のスモーク (判定は INCOMPLETE 固定で合格と読めない・exit 4)。"""
    if not ruler_json or not os.path.isfile(ruler_json):
        raise FileNotFoundError(f"--ruler-json (P1 の ruler.json) が必要: {ruler_json!r} (黙って再計算には切り替えない)")
    g = R.Golden(golden_path)
    capture_phase, phase_src, phase_err = resolve_capture_phase(g, golden_path, meta_path)       # golden 自体から判定 (meta は照合)
    if phase_err:
        return _early_invalid({"golden": golden_path, "modes": list(modes), "input_modes": list(input_modes), "smoke": bool(smoke),
                               "capture_phase": capture_phase, "capture_phase_source": phase_src}, out_dir, phase_err,
                              f"捕捉種別を確定できない: {phase_err}")
    slim_dir = check_slim_dir(export_slim, slim_root, capture_phase) if export_slim else None
    bl = blocks if blocks else R.detect_blocks(g.keys())
    if not bl:
        raise SystemExit("[block_sim] FAIL: in_hidden/out の揃う block が golden に無い")
    with open(ruler_json, encoding="utf-8") as f:
        rj = json.load(f)
    base = {"golden": golden_path, "modes": list(modes), "input_modes": list(input_modes), "smoke": bool(smoke),
            "capture_phase": capture_phase, "capture_phase_source": phase_src}

    # --- M-B: 計算前に golden manifest を照合 (ruler.json の manifest キーを先に読む)。不一致なら即停止 (exit 6) ---
    for k in (rj.get("manifest") or {}):
        if g.has(k):
            g.get(k)
    mc = check_manifests(rj.get("manifest"), g.manifest)
    if mc["status"] == "mismatch":
        return _early_stop(base, out_dir, mc)

    # --- 入力の整合 (計算前に分かる分)。INCOMPLETE として判定に載せる ---
    pre_incomplete = []
    rc = (rj.get("constants") or {}).get("MASSIVE_FACTOR")
    if rc != R.MASSIVE_FACTOR:
        pre_incomplete.append({"reason": "massive_factor_mismatch", "ruler": rc, "script": R.MASSIVE_FACTOR})
    ruler_block_set = {r["block"] for r in rj["blocks"]}
    full_blocks = set(bl) == ruler_block_set
    if not full_blocks:
        pre_incomplete.append({"reason": "smoke_blocks_subset" if smoke else "blocks_differ_from_ruler",
                               "blocks": sorted(bl), "ruler_blocks": sorted(ruler_block_set),
                               "hint": None if smoke else "意図した部分実行なら --smoke を付ける"})
    missing_p4 = [m for m in P4_MODES if m not in modes]
    if missing_p4:
        pre_incomplete.append({"reason": "smoke_p4_modes_missing" if smoke else "p4_modes_missing", "missing": missing_p4})
    if smoke:
        pre_incomplete.append({"reason": "smoke_run"})
    ruler_blocks = [r for r in rj["blocks"] if r["block"] in bl]
    ruler_rel = ruler_from_blocks(ruler_blocks)
    expected_keys = {(b, n) for b in bl for n in BRANCHES}

    # --- slim: 既存ファイルの黙った上書きを禁止 (計算前に判定)・部分集合 run は別名の manifest ---
    manifest_name = "manifest.json" if full_blocks else "manifest.partial_" + "_".join(str(b) for b in sorted(bl)) + ".json"
    if slim_dir:
        existing = [q for q in [os.path.join(slim_dir, f"block{b}.safetensors") for b in bl] + [os.path.join(slim_dir, manifest_name)]
                    if os.path.exists(q)]
        if existing and not slim_overwrite:
            raise FileExistsError(f"slim の既存ファイルを上書きしない: {existing} (--slim-overwrite で明示)")

    def _arr(key, shape):
        return torch.from_numpy(np.ascontiguousarray(g.get(key))).to(torch.float32).reshape(*shape)
    cos = _arr("dit_rope_cos_f32", (-1, dims.head_dim))
    sin = _arr("dit_rope_sin_f32", (-1, dims.head_dim))
    emb = _arr("dit_embedded_timestep_f32", (1, -1))
    temb = _arr("dit_temb_f32", (1, -1))

    report = dict(base)
    report.update(constants={"FID_PASS": FID_PASS, "FID_STOP": FID_STOP, "massive_factor": R.MASSIVE_FACTOR,
                             "P4_STOP_RATIO": P4_STOP_RATIO}, blocks=[], full_blocks=full_blocks)
    fid_where, fid_missing = [], []
    rel_tab = {m: {i: {} for i in input_modes} for m in SCHEME_MODES}
    rel_p4 = {m: {i: {} for i in input_modes} for m in P4_MODES}          # 往復だけの誤差 (同入力モードの fp32 sim との差)
    all_vs_f16 = {}
    nonfinite = {m: {i: {} for i in input_modes} for m in SCHEME_MODES}
    rel_massive = {m: {i: {} for i in input_modes} for m in SCHEME_MODES}
    massive_blocks = set()
    slim_manifest = {}
    order = sorted(modes, key=lambda m: m != "fp32")                       # fp32 を先に (P4 の分母側 y に使う)
    for b in bl:
        t0 = time.time()
        raw = store.block(b)
        x_in = torch.from_numpy(R.as_sc(g.get(_gkey(b, "in_hidden")), "in_hidden").astype(np.float32)).unsqueeze(0)
        ctx = torch.from_numpy(np.ascontiguousarray(g.get(_gkey(b, "in_ctx")))).to(torch.float32)
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0)
        mask, _, _ = R.massive_mask(x_in[0].double().numpy())
        iso = isolated_inputs(g, b)
        d_ref = R.as_sc(g.get(_gkey(b, "out")), "out") - x_in[0].double().numpy()
        s_, c_ = x_in.shape[1], x_in.shape[2]
        gref = {n: R.as_gate(g.get(_gkey(b, f"norm{i}_gate")), s_, c_) for i, n in enumerate(BRANCHES, 1)}
        entry = {"block": b, "n_massive": int(mask.sum()), "massive_token_idx": [int(i) for i in np.nonzero(mask)[0]], "modes": {}}
        if entry["n_massive"] > 0:
            massive_blocks.add(b)
        keep, gy_store, layout_notes = {}, {}, {}
        for mode in order:
            pol = POLICIES[mode]
            W = prepare_weights(raw, pol)
            me = {}
            for inp in input_modes:
                sim = Sim(pol, dims)
                with torch.no_grad():
                    _, rec = sim.run_block(x_in, ctx, emb, temb, cos, sin, W, branch_inputs=(iso if inp == "isolated" else None))
                ent = {"branch": branch_metrics(rec, g, b, mask), "nonfinite": sim.nonfinite, "nonfinite_where": dict(sim.nf_where),
                       "logit": {k: {"max": v[0], "min": v[1]} for k, v in sim.logit.items()}}
                if inp == "chained":
                    out_sim = rec["out"].double().numpy()[0]
                    ent["out"] = R.metrics(out_sim, R.as_sc(g.get(_gkey(b, "out"))))
                    ent["delta"] = R.metrics(out_sim - x_in[0].double().numpy(), d_ref)
                    if mode == "bf16_fr" and g.has(f"dit_b{b}_tfbf16_attn1_out_f32"):
                        ent["vs_tfbf16_y"] = {n: R.rel_l2(rec[f"{n}_out"].double().numpy()[0],
                                                          R.as_sc(g.get(f"dit_b{b}_tfbf16_{n}_out_f32"))) for n in BRANCHES}
                if mode == "fp32":
                    exp = EXPECTED_CHAINED if inp == "chained" else EXPECTED_ISOLATED
                    cmp_, missing = compare_rec(rec, g, b, skip=(("in_hidden", "out") if inp == "isolated" else ("in_hidden",)))
                    ent["fidelity"], ent["missing_keys"] = cmp_, missing
                    for k in sorted(exp - set(cmp_)):
                        fid_missing.append(f"b{b}/{inp}/{k}")
                    for k, v in cmp_.items():
                        fid_where.append((v["rel_l2"], f"b{b}/{inp}/{k}"))
                    if inp == "chained":
                        for t in ("attn1", "attn2"):
                            for qk in ("q", "k"):
                                nt = cmp_.get(f"{t}_{qk}_normed", {}).get("layout")
                                if nt:
                                    layout_notes[_gkey(b, f"{t}_{qk}_normed")] = nt
                me[inp] = ent
                if mode in rel_tab:
                    for n in BRANCHES:
                        rel_tab[mode][inp][(b, n)] = ent["branch"][n]["all"]["gy_fp32_gate"]["rel_l2"]
                if mode == "fp32" or mode in P4_MODES:
                    gy_store[(mode, inp)] = {n: (gref[n] * rec[f"{n}_out"].double().numpy()[0]).astype(np.float32) for n in BRANCHES}
                if mode in P4_MODES and ("fp32", inp) in gy_store:
                    for n in BRANCHES:                                      # M-A: 分子 = 同入力モードの fp32 sim の gy との差
                        rel_p4[mode][inp][(b, n)] = R.rel_l2(gy_store[(mode, inp)][n], gy_store[("fp32", inp)][n])
                if mode in SCHEME_MODES:
                    nonfinite[mode][inp][b] = sim.nonfinite
                    for n in BRANCHES:
                        gm = ent["branch"][n]["massive"]["gy_fp32_gate"]
                        if gm.get("n_tokens", 0) > 0:
                            rel_massive[mode][inp][(b, n)] = gm["rel_l2"]
                if slim_dir and mode in ("fp32",) + SCHEME_MODES:           # 保持は mod_m と *_out (+ RoPE 後 q/k) だけ
                    keep[(mode, inp)] = ({k: t for k, t in rec.items() if k.endswith("_out") or k == "out"}, dict(sim.mod_m), dict(sim.roped))
                del rec
            entry["modes"][mode] = me
            del W
        for inp in input_modes:
            if ("fp32_wrt_all", inp) in gy_store and ("fp32_wrt_f16path", inp) in gy_store:
                for n in BRANCHES:
                    all_vs_f16.setdefault(f"b{b}/{n}", {})[inp] = R.rel_l2(gy_store[("fp32_wrt_all", inp)][n],
                                                                          gy_store[("fp32_wrt_f16path", inp)][n])
        del gy_store
        if slim_dir:
            derived = {"golden_derived": {f"iso_in_{n}": iso[n].numpy()[0] for n in BRANCHES}, "sim_derived": {}}
            if ("fp32", "chained") in keep:
                for i, m in keep[("fp32", "chained")][1].items():
                    derived["sim_derived"][f"sim_fp32_mod{i}_m"] = m.numpy()
            for mode in SCHEME_MODES:
                if (mode, "chained") in keep:
                    outs, _m, roped = keep[(mode, "chained")]
                    for k, t in outs.items():
                        derived["sim_derived"][f"sim_{mode}_{k}"] = t.numpy()
                    for qk, t in roped.items():
                        derived["sim_derived"][f"sim_{mode}_attn1_{qk}_roped"] = t.numpy()
                if (mode, "isolated") in keep:
                    for n in BRANCHES:
                        derived["sim_derived"][f"sim_{mode}_iso_{n}_out"] = keep[(mode, "isolated")][0][f"{n}_out"].numpy()
            slim_manifest[f"block{b}"] = export_slim_block(g, b, derived, slim_dir, layout_notes, overwrite=slim_overwrite, capture_phase=capture_phase)
        entry["elapsed_sec"] = round(time.time() - t0, 1)
        report["blocks"].append(entry)
        print(f"[block_sim] b{b} done {entry['elapsed_sec']}s", flush=True)

    # --- M-D: massive の n / token 添字を P1 と照合 ---
    post_incomplete = []
    for e in report["blocks"]:
        rb = next((r for r in rj["blocks"] if r["block"] == e["block"]), None)
        rmz = (rb or {}).get("massive")
        if not rmz or "n_massive" not in rmz or "massive_token_idx" not in rmz:
            post_incomplete.append({"reason": "ruler_massive_info_missing", "block": e["block"]})
        elif rmz["n_massive"] != e["n_massive"] or list(rmz["massive_token_idx"]) != e["massive_token_idx"]:
            # 添字は全件同士で比べる (旧 ruler の [:64] 切り詰め版は n_massive > 64 のとき不一致 = ruler_idx_truncated として報告)
            post_incomplete.append({"reason": "massive_mismatch_vs_ruler", "block": e["block"], "sim_n": e["n_massive"],
                                    "ruler_n": rmz["n_massive"], "sim_idx": e["massive_token_idx"][:8], "ruler_idx": list(rmz["massive_token_idx"])[:8],
                                    "ruler_idx_truncated": len(rmz["massive_token_idx"]) != rmz["n_massive"]})
    extra_incomplete = pre_incomplete + post_incomplete

    worst = max(fid_where) if fid_where else None
    max_rel = worst[0] if worst else float("nan")
    report["fidelity_max"] = {"rel_l2": max_rel, "where": worst[1] if worst else None}
    report["ruler_rel"] = {f"b{k[0]}/{k[1]}": v for k, v in ruler_rel.items()}
    rg = {}
    for r in ruler_blocks:
        tf = r.get("tfbf16") or {}
        rg[f"b{r['block']}"] = {
            "delta_all": tf.get("delta", {}).get("all", {}).get("rel_l2"),
            "out_all": tf.get("out", {}).get("all", {}).get("rel_l2"),
            "branches": {n: {gn: tf.get("branches", {}).get(gn, {}).get(n, {}).get("gy_fp32_gate", {}).get("rel_l2")
                             for gn in ("all", "massive", "non_massive")} for n in BRANCHES}}
    report["ruler_groups"] = rg
    report["manifest_check"] = mc
    have_schemes = all(m in modes for m in SCHEME_MODES)
    if "fp32" in modes and have_schemes:
        ruler_massive = {(r["block"], n): ((r.get("tfbf16") or {}).get("branches", {}).get("massive", {}).get(n, {})
                                           .get("gy_fp32_gate", {}).get("rel_l2")) for r in ruler_blocks for n in BRANCHES}
        report["verdict"] = judge(max_rel, rel_tab, ruler_rel, input_modes, expected_keys, nonfinite, fid_missing, mc,
                                  massive_blocks, rel_massive, ruler_massive, extra_incomplete)
        if set(input_modes) != set(INPUT_MODES) and report["verdict"]["overall"] in ("PASS", "HOLD"):
            report["verdict"]["overall"] = "INCOMPLETE"
            report["verdict"]["incomplete"].append({"reason": "input_modes_not_both"})
    else:
        report["verdict"] = {"overall": "INCOMPLETE", "c1": judge_fidelity(max_rel) if "fp32" in modes else "n/a", "stops": [],
                             "incomplete": extra_incomplete, "note": "fp32 と scheme 2 案の全てを走らせていないため合否は出さない"}
    if all(m in modes for m in P4_MODES) and have_schemes:
        fidv = report["verdict"].get("c1", "n/a") if "fp32" in modes else "n/a"
        report["p4"] = judge_p4(rel_p4, rel_tab, input_modes, fid_verdict=fidv)
        report["p4"]["all_vs_f16path"] = all_vs_f16
        report["p4"]["wrt_vs_fp32sim"] = {m: {i: {f"b{k[0]}/{k[1]}": v for k, v in d.items()} for i, d in rel_p4[m].items()} for m in P4_MODES}
    report["logit_check_b25_attn1"] = _logit_check(bl, rj, report["blocks"], modes, input_modes)
    report["exit_code"] = exit_code(report)
    report["manifest"] = {"golden": g.manifest, "weights": store.manifest}
    os.makedirs(out_dir, exist_ok=True)
    if slim_dir:
        ov = report["verdict"]["overall"]
        status = "INVALID" if ov in ("STOP", "INCOMPLETE") else "VALID"
        man_path = os.path.join(slim_dir, manifest_name)
        marker = os.path.join(slim_dir, "INVALID." + manifest_name + ".txt")
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump({"status": status, "capture_phase": capture_phase, "capture_phase_source": phase_src, "verdict_overall": ov, "p4_verdict": (report.get("p4") or {}).get("verdict"),
                       "exit_code": report["exit_code"], "smoke": bool(smoke), "partial": not full_blocks, "blocks": sorted(bl),
                       "script_sha256": _file_sha(os.path.abspath(__file__)), "ruler_json_sha256": _file_sha(ruler_json),
                       "head": _git_head(), "policies": {k: asdict(v) for k, v in POLICIES.items()},
                       "weights_manifest": store.manifest, "note": SLIM_NOTE, "golden": golden_path, "files": slim_manifest},
                      f, ensure_ascii=False, indent=1, default=str)
        if status == "INVALID":
            with open(marker, "w", encoding="utf-8") as f:
                f.write(f"INVALID: 判定 {ov} (exit {report['exit_code']}) の run が書いた slim。使わないこと。{verdict_origin(report)}\n")
        elif os.path.exists(marker):
            os.remove(marker)
    with open(os.path.join(out_dir, "block_sim.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    txt = format_report(report, ruler_rel)
    with open(os.path.join(out_dir, "block_sim.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    return report


def _comparison_table(rep, ruler_rel):
    """枝ごとに scheme 2 案の 余裕 (sim/物差し・all と massive・chained/isolated)・合否・delta/out を並べる。推奨は書かない。"""
    v = rep["verdict"]
    L = ["[4b] 枝出力 FP16(f16out) / FP32(f32out) 比較表 (数値提示のみ。余裕 = sim/物差し・小さいほど余裕・合否は judge の枝判定)"]
    if "branch_ok" not in v:
        return L + ["  (判定が出せていないため省略)"]
    rg = rep["ruler_groups"]
    for e in rep["blocks"]:
        b = e["block"]
        for n in BRANCHES:
            for m in SCHEME_MODES:
                if m not in e["modes"]:
                    continue
                cells = []
                for inp in rep["input_modes"]:
                    br = e["modes"][m][inp]["branch"][n]
                    ra = ruler_rel.get((b, n))
                    x = br["all"]["gy_fp32_gate"]["rel_l2"]
                    cell = f"{inp}: all x{x / ra:.2f}" if ra and math.isfinite(ra) and ra > 0 else f"{inp}: all {_fmt(x)}"
                    gm = br["massive"]["gy_fp32_gate"]
                    rm = rg.get(f"b{b}", {}).get("branches", {}).get(n, {}).get("massive")
                    if gm.get("n_tokens", 0) > 0:
                        cell += f" massive x{gm['rel_l2'] / rm:.2f}" if rm else f" massive {_fmt(gm['rel_l2'])}"
                    cells.append(cell)
                ch = e["modes"][m].get("chained", {})
                resid = f" | delta={_fmt(ch['delta']['rel_l2'])} out={_fmt(ch['out']['rel_l2'])}" if "delta" in ch and n == "ff" else ""
                ok = v["branch_ok"].get(m, {}).get(f"b{b}/{n}")
                L.append(f"  b{b:<3} {n:<6} {m:<14} {'PASS' if ok else 'FAIL'}  " + "  ".join(cells) + resid)
    return L


def format_report(rep, ruler_rel):
    L = [verdict_origin(rep)]                                  # 先頭行 = 判定と STOP/INCOMPLETE の出所
    lg = rep.get("logit_check_b25_attn1", {"status": "not_applicable"})
    if lg["status"] in ("mismatch", "missing_offline", "missing_sim"):
        L.append("!" * 78)
        if lg["status"] == "mismatch":
            L.append(f"!! WARNING logit 不一致: sim(fp32) max={lg['sim_max']:.4f} / P1 オフライン max={lg['offline_max']:.4f}  "
                     "→ P1 の 216.14 (P6 要否の前提) か sim の RoPE/layout のどちらかが誤り。P3 判定とは別に PL へ上げること")
        else:
            L.append(f"!! WARNING logit 照合ができていない ({lg['status']}): P6 要否の前提が未裏取り。P3 判定とは別に PL へ上げること")
        L.append("!" * 78)
    v = rep["verdict"]
    L += [f"golden: {rep['golden']}", f"modes: {rep['modes']}  inputs: {rep['input_modes']}",
          f"exit_code={rep['exit_code']} (0 PASS / 1 STOP / 2 HOLD / 3 例外 / 4 INCOMPLETE / 5 PASS だが logit 警告)", ""]
    fm = rep["fidelity_max"]
    L.append(f"[1] fp32 vs golden 全中間量 rel_l2 の最大 = {_fmt(fm['rel_l2'])} at {fm['where']}  (合格 <= {FID_PASS:g} / 停止 > {FID_STOP:g})")
    for e in rep["blocks"]:
        fp = e["modes"].get("fp32")
        if not fp:
            continue
        for inp, ent in fp.items():
            items = sorted(((v2["rel_l2"], k) for k, v2 in ent["fidelity"].items()), reverse=True)[:5]
            L.append(f"  b{e['block']} {inp}: 上位 " + ", ".join(f"{k}={_fmt(x)}" for x, k in items)
                     + (f"  missing={ent['missing_keys']}" if ent["missing_keys"] else ""))
    L.append("")
    cols = [(m, i) for m in rep["modes"] if m in SCHEME_MODES + ("bf16_fr",) for i in rep["input_modes"]]
    L.append("[2] 枝誤差 gy_fp32_gate rel_l2 (群 all) と 余裕 = sim / 物差し (<1 が合格側・判定は rel_l2 <= 物差し)")
    L.append("  block 枝     物差し      " + "  ".join(f"{m}/{i}" for m, i in cols))
    for e in rep["blocks"]:
        for n in BRANCHES:
            rr = ruler_rel.get((e["block"], n), float("nan"))
            row = [f"  b{e['block']:<4} {n:<6} {_fmt(rr):<11}"]
            for m, i in cols:
                x = e["modes"][m][i]["branch"][n]["all"]["gy_fp32_gate"]["rel_l2"]
                row.append(f"{_fmt(x)} (x{x / rr:.2f})" if rr and math.isfinite(rr) and rr > 0 else _fmt(x))
            L.append("  ".join(row))
    L.append("")
    L.append("[2b] 群別 gy_fp32_gate rel_l2。massive 群は massive token のある block で判定対象 (2026-10-30 決裁)・non_massive は表示のみ。物差し側は P1 tfbf16")
    for e in rep["blocks"]:
        rg = rep["ruler_groups"].get(f"b{e['block']}", {}).get("branches", {})
        for n in BRANCHES:
            parts = [f"  b{e['block']:<3} {n:<6} 物差し(massive={_fmt(rg.get(n, {}).get('massive'))} non={_fmt(rg.get(n, {}).get('non_massive'))})"]
            for m, i in cols:
                bm = e["modes"][m][i]["branch"][n]

                def f1(gn):
                    return _fmt(bm[gn]["gy_fp32_gate"]["rel_l2"]) if bm[gn]["gy_fp32_gate"].get("n_tokens", 0) else "-"
                parts.append(f"{m}/{i}(m={f1('massive')} n={f1('non_massive')})")
            L.append(" ".join(parts))
    L.append("")
    L.append("[2c] 残差に対する量 (chained・rel_l2)。物差し = P1 tfbf16 (all)")
    for e in rep["blocks"]:
        rg = rep["ruler_groups"].get(f"b{e['block']}", {})
        parts = [f"  b{e['block']:<3} 物差し(delta={_fmt(rg.get('delta_all'))} out={_fmt(rg.get('out_all'))})"]
        for m in rep["modes"]:
            ent = e["modes"][m].get("chained")
            if ent and "delta" in ent and m != "fp32":
                parts.append(f"{m}(delta={_fmt(ent['delta']['rel_l2'])} out={_fmt(ent['out']['rel_l2'])})")
        L.append(" ".join(parts))
    for e in rep["blocks"]:
        ent = e["modes"].get("bf16_fr", {}).get("chained", {})
        if "vs_tfbf16_y" in ent:
            L.append(f"  b{e['block']} bf16_fr vs tfbf16 (同条件の整合確認) y rel_l2: " + ", ".join(f"{n}={_fmt(x)}" for n, x in ent["vs_tfbf16_y"].items()))
    L.append("")
    for e in rep["blocks"]:
        for m in rep["modes"]:
            for i, ent in e["modes"][m].items():
                if ent["nonfinite"]:
                    wh = ", ".join(f"{k}={v}" for k, v in sorted(ent.get("nonfinite_where", {}).items(), key=lambda kv: -kv[1]))
                    L.append(f"  WARN b{e['block']} {m}/{i}: 丸めで非有限 {ent['nonfinite']} 要素 (scheme は不合格扱い) 発生箇所(丸め点=要素数): {wh}")
    mc = rep["manifest_check"]
    L.append(f"[3] golden manifest 照合 (P1 ruler.json vs sim 読み): status={mc['status']} common={mc['common']} mismatch={mc['mismatch'][:5]}")
    if lg["status"] == "match":
        L.append(f"[3b] b25 attn1 logit (fp32 sim) max={lg['sim_max']:.4f} min={lg['sim_min']:.4f} / P1 オフライン max={lg['offline_max']:.4f} 一致")
    else:
        L.append(f"[3b] b25 attn1 logit 照合: {lg['status']}")
    L.append("[4] 判定: " + json.dumps({k: v[k] for k in v if k not in ("branch_ok",)}, ensure_ascii=False))
    if "branch_label" in v:
        L.append(f"  事実ラベル (推奨ではない・FP16/FP32 の選択はユーザー): {v['branch_label']}")
    L += _comparison_table(rep, ruler_rel)
    p4 = rep.get("p4")
    if p4:
        L.append(f"[5] P4 重み往復だけの誤差 / scheme 誤差 (分子 = 往復重み fp32 計算の gy と同入力モードの fp32 sim の gy の rel_l2。"
                 f"比 >= {p4['stop_ratio']} で flagged・verdict は集合 f16path のみ) → {p4['verdict']}"
                 f" (f16out: {p4.get('verdict_f16out')} / f32out: {p4.get('verdict_f32out')})"
                 + (f"  reason={p4['reason']}" if p4.get("reason") else ""))
        for wm, d in p4["sets"].items():
            for sm, x in d.items():
                w = max(x["ratios"].values()) if x["ratios"] else float("nan")
                L.append(f"  {wm} vs {sm}: 最大比 {w:.3f} flagged={x['flagged']}")
        if p4.get("all_vs_f16path"):
            L.append("  wrt_all と wrt_f16path の差 (gy 同士の rel_l2 = 変調 linear 重みの往復の寄与・§5.2 の確認用。0 に近ければ FP32 経路の重みは往復しても消える):")
            for k, d in sorted(p4["all_vs_f16path"].items()):
                L.append(f"    {k}: " + ", ".join(f"{inp}={_fmt(x)}" for inp, x in d.items()))
    return "\n".join(L)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Anima A2-P P3/P4/P5: 計画方式の DiT block 模擬 (golden 突合・判定・slim golden)")
    ap.add_argument("--golden", required=True)
    ap.add_argument("--weights", required=True, help="anima-base-v1.0.safetensors (on-disk BF16)")
    ap.add_argument("--name-map", dest="name_map", required=True, help="P2 の anima_name_map.json")
    ap.add_argument("--out-dir", dest="out_dir", required=True)
    ap.add_argument("--ruler-json", dest="ruler_json", default=None,
                    help="P1 の ruler.json (通常実走では必須・無ければエラー。--nfloor-only では任意 = 指定すると manifest を照合)")
    ap.add_argument("--meta", default=None,
                    help="golden の meta JSON (任意)。capture_phase は golden 自体 (dit_b0_in_ctx と pos/neg_adapter_out_512 の bit 一致) から判定し、"
                         "meta の値と食い違えば exit 6。meta に io_sha256 があれば golden ファイルの sha256 と照合 (不一致は exit 6)")
    ap.add_argument("--nfloor-only", dest="nfloor_only", action="store_true",
                    help="N_floor (gemm_f64_accumulate 変種との差) だけを測って --nfloor-out に書く (判定の実走はしない)")
    ap.add_argument("--nfloor-out", dest="nfloor_out", default=None, help="N_floor JSON の出力先 (ruler とは別ファイル)")
    ap.add_argument("--nfloor-overwrite", dest="nfloor_overwrite", action="store_true")
    ap.add_argument("--blocks", default=None)
    ap.add_argument("--modes", default=",".join(ALL_MODES + P4_MODES))
    ap.add_argument("--inputs", default=",".join(INPUT_MODES))
    ap.add_argument("--smoke", action="store_true",
                    help="block 部分集合・モード不足を承知のスモーク実走。判定は INCOMPLETE 固定 (exit 4) で合格と読めない")
    ap.add_argument("--slim-overwrite", dest="slim_overwrite", action="store_true", help="既存の slim ファイルの上書きを明示的に許可")
    ap.add_argument("--export-slim", dest="export_slim", default=None,
                    help="P5: slim golden の出力先。<repo>/models/anima/golden_a2_slim 配下のみ許可")
    a = ap.parse_args()
    modes = tuple(a.modes.split(","))
    for m in modes:
        if m not in POLICIES:
            ap.error(f"未知のモード {m}")
    if a.nfloor_only:
        if not a.nfloor_out:
            ap.error("--nfloor-only には --nfloor-out が必要")
    elif not a.ruler_json:
        ap.error("--ruler-json が必要 (通常実走)")
    try:
        store = WeightStore(a.weights, a.name_map)
        bl = [int(x) for x in a.blocks.split(",")] if a.blocks else None
        if a.nfloor_only:
            _, code = run_nfloor(a.golden, store, a.nfloor_out, bl, a.ruler_json, a.meta, overwrite=a.nfloor_overwrite)
            sys.exit(code)
        rep = run(a.golden, store, a.out_dir, bl, modes, tuple(a.inputs.split(",")), a.ruler_json, export_slim=a.export_slim,
                  smoke=a.smoke, slim_overwrite=a.slim_overwrite, meta_path=a.meta)
    except Exception:
        import traceback
        traceback.print_exc()
        print("[block_sim] 例外終了 (exit 3 = STOP の 1 とは別)", file=sys.stderr)
        sys.exit(3)
    sys.exit(rep["exit_code"])


if __name__ == "__main__":
    main()
