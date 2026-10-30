#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dollma_dump_anima_golden.py — Anima 自作実装トラック A0: golden ダンプ (FP32)。

目的 (計画: Anima 自作実装トラック A0):
  Anima (Cosmos-Predict2 2B DiT + Qwen3 0.6B TE + Qwen-Image VAE) を C++/CUDA/OV で自作する際の
  「正解」を、固定 prompt / 固定 seed / 固定初期 noise で FP32 ダンプする。
  形式は scripts/dollma_dump_unet_golden.py に合わせる:
    <name>_f32 / <name>_f16 (f16 は |x|<=65504 のみ)・大きい 4D 以上は左上クロップ <name>_crop_f32。
    token id は <name>_i64 (整数・クロップ/f16 無し)。
  追加で JSON サイドカー (anima_golden_meta.json) に prompt・seed・sigmas・活性値表・VAE 検証を出す。

ダンプ内容 (anima_io.safetensors):
  tokens : pos/neg の Qwen3 token ids・T5 token ids・T5 weights
  TE     : last_hidden_state (pos/neg)・layer0 出力・最終層(final norm 前)出力
  adapter: llm_adapter 出力 (pad 前 / 512 pad 後)
  DiT    : patch_embed 入力(17ch)/出力・time_proj・temb・embedded_timestep・rope cos/sin・
           block0 の入出力と内部 (norm1/2/3 の modulation 後と gate・attn1・attn2・ff)・norm_out・proj_out・
           step0 / 最終 step の model 出力 (cond/uncond/CFG 後)
  sampler: sigmas (simple schedule + Euler)・x_step0・x_after_step0・最終 latent
  VAE    : decode 入力 z (latents_std/mean で逆正規化後)・decode 出力 [-1,1]・PNG

活性値表 (anima_golden_meta.json の "activations"):
  各段の max|x|・p99.9|x|・rms・FP16 余裕 (65504/max)。Qwen3 は先頭 token に massive activation が出るため
  TE 層は先頭 token とそれ以外を分けて記録する。FP16 で足りるか (A2 の判断材料) の一覧は "fp16_summary"。

VAE 検証 ("vae_check"):
  causal conv3d を T=1 で「時間核の最終スライス (index = 2*pad_t) だけの conv2d」に置換した版と
  元の decode (feat_cache 経路) の max / MAE。upsample3d の time_conv が T=1 では呼ばれないことも確認。

A0' 拡張 (Anima A2 の 4 block 部品 parity 用・既定引数では従来出力の safetensors と bit 一致する設計・研究機で要確認):
  --capture-blocks 0,15,25,27 (または a2)
      tensor 捕捉する DiT block を指定 (既定 "0" = 従来どおり block0 のみ。block0 は常に含める =
      ctx 一致ゲートが dit_b0_in_ctx を使うため)。block N の保存名は block0 と同じ型の dit_b{N}_*
      (in_hidden / in_ctx / norm{1,2,3}_mod・_gate / attn1_out / attn2_out / ff_out / out)。
      block27 の出力 = dit_b27_out。
      容量: 1 block あたり f32 ~270MB (+ f16 版が範囲内なら ~半分) → 3 block 追加で ~+1.3GB。
  --extra-hooks
      未測定段の hook を追加 (活性値表と、捕捉 block の tensor 保存):
        DiT: attn1/attn2 の to_q / to_k / to_v 出力 (norm 前)・norm_q / norm_k 出力 (保存のみ)・
             P·V 出力 (= to_out[0] の入力)・ff pre-GELU (ff.net[0].proj 出力・8192 幅)・
             adaLN-LoRA 中間 256 (norm{1,2,3}.linear_1 出力)・norm_out.linear_1 出力
        adapter: 各 block の self/cross の q/k/v_proj 出力・P·V (o_proj 入力)・pre-GELU (mlp[0] 出力)
        attention logit: F.scaled_dot_product_attention を一時的に包み、DiT/adapter の各 attention で
             logit = (q·k^T)*scale の max/min を全 step running で記録 (出力 tensor には触れない)。
             活性値表 "allsteps/dit/blockNN_attn{1,2}_logit" (max_abs=|logit| の最大) と
             meta["attn_logit"] (max/min/呼び出し回数)。
      容量: 捕捉 block 1 つあたり追加 f32 ~450MB (ff pre-GELU 134MB が最大) → 4 block で ~+1.8GB (+ f16 版)。
      RAM: tensors dict (f32) と build_save_dict の複製で ~2 倍 → ピーク +数 GB を見込む。
      logit は GPU 上で head 2 本ずつ fp32 matmul する (cuda 推奨・CPU だと attn1 が ~数十秒/回)。
  --dtype fp32|bf16
      fp32 (既定) = 従来。bf16 = 重み・活性を bf16 で実行する full-bf16 run を同じ capture で出す
      (block 間で誤差が累積する = A3 e2e の物差し・A2 判定には使わない)。保存は f32 に上げる (meta に run_dtype)。
      bf16 では denoised_step0 ref 突合 (限界 1e-5) と VAE conv2d 置換比較は意味が無いので gate から外す
      (denoised_step0_ref_diff は情報として meta に残す)。出力先 (--out-dir) は fp32 と分けること。
  --tf-bf16 (--dtype fp32 のみ)
      A2 の bf16 物差し (teacher-forcing)。step0 cond で各捕捉 block の入力を bf16 化して当該 block の bf16 コピーに
      単独で通し dit_b{N}_tfbf16_* で保存 (誤差非累積・rope cos/sin は FP32 のまま)。A2-2 の閾値はこちらを使う。

--logit-per-step (A2-P P6・既定 OFF・OFF では従来出力と bit 不変)
      block25 attn1 (--logit-block で変更可) の attention logit ((q·k^T)*scale・RoPE 後) の max/min と位置 (head,q,k) を
      step × (cond / uncond) ごとに記録し、<out-dir>/anima_logit_per_step.json へ書く (golden とは別ファイル・別ディレクトリ必須)。
      step0 cond の max はオフライン計算 (216.1411・位置 (13,1851,64)・`docs/anima-plan.md` §5.3 P1 [4]) と直接比較して
      json の "check_step0_cond_vs_offline" に match/mismatch を出す。不一致ならオフライン計算 (RoPE/layout) の誤りと読む。
      --extra-hooks とは併用不可 (SDPA の二重包みを避ける)・--out-dir に既存 golden (anima_io.safetensors) があれば拒否。
      --denoise first で step0 だけの軽量確認もできる。出力 golden は新 golden であり正典化はユーザー決裁。

--capture-phase {cond,uncond} (A2-2 U0・既定 cond = 従来どおり・既定出力 bit 不変)
      block 内部捕捉・--extra-hooks の保存・--tf-bf16 を、step0 の cond forward (既定) ではなく uncond forward で行う。
      cond forward 側は捕捉しない。キー名は cond の走行と同じ (dit_b{N}_* 等) なので P1 / P3 / slim は --golden の差し替えだけで使える。
      別プロセス・別 --out-dir の走行にすること (RAM 19.3GB の 2 倍を避ける・既存 golden のある out-dir は
      --logit-per-step と同じガードで拒否)。meta["capture_phase"] に記録 (既定 cond でも記録するのは meta のみ・
      io safetensors には影響しない)。uncond では ctx ゲートは dit_b0_in_ctx == neg_adapter_out_512 を見る
      (ゲート名 b0_ctx_equals_neg_adapter_out)。
      uncond run の U1 ゲート (a)〜(d) は --check-uncond COND_IO UNCOND_IO で一括確認する (下記)。
  --check-uncond COND_IO UNCOND_IO   (重み不要・exit 0 = 全ゲート PASS)
      (a) dit_out_step0_uncond・traj_x_*・denoised_* が bit 一致 / (b) uncond の dit_b0_in_hidden == cond の同キー /
      (c) uncond の dit_b0_in_ctx (と b15/25/27 = --capture-blocks a2 前提) == uncond ファイル内の neg_adapter_out_512・
      neg_adapter_out_512 が cond と bit 一致 /
      (d) dit_temb・dit_embedded_timestep・dit_rope_cos・dit_rope_sin (+ dit_time_proj・dit_patch_embed_in) が bit 一致。
  --exclude-regex RE (--compare --common 併用・複数可)
      比較から除外するキーの正規表現 (re.search)。uncond 走行との共通キー比較では
      '^dit_b[0-9]+_' と '^dit_(norm_out|proj_out)_out' を除外する (block 内部と、cond/uncond で値が違う出力段)。

決定性:
  --determinism = 同一プロセス内で 2 回ダンプして bit 一致を確認 (複数 block capture とは併用不可 = RAM 2 倍)。
  --compare A.safetensors B.safetensors = 既存 2 ファイルの bit 一致確認 (プロセス跨ぎ用・重み不要)。
      --common を付けると共通キーのみ比較 (片側のみのキーは列挙だけ・共通 0 件は FAIL)。

使い方 (研究機・anima venv の python で。重みパスは dollma_probe_anima.py の定数を流用):
  models/anima/.venv/Scripts/python.exe scripts/dollma_dump_anima_golden.py --selftest
  models/anima/.venv/Scripts/python.exe scripts/dollma_dump_anima_golden.py ^
      --out-dir models/anima/golden --device cpu --denoise first            # 軽量 (最初の 1 step だけ)
  models/anima/.venv/Scripts/python.exe scripts/dollma_dump_anima_golden.py ^
      --out-dir models/anima/golden --device cuda --denoise full --determinism   # 本番

比較可能性 (重要): 本 golden は E-4 probe と「steps=30 / simple schedule / cfg=4.0」だけ揃えた。
E-4 は sampler=er_sde・seed=1000-1003・bf16 であり、本 golden (Euler・seed=1234・fp32) とは画像を直接比較できない。
あくまで自作実装 (C++/CUDA) の数値突合用の基準で、E-4 の画質評価とは別物。

メモリ: --device cuda では DiT FP32 重み ~8.4GB + TE 2.4GB に活性 ~8GB で 16GB を超えうるため、
encode 後に TE を、denoise 後に DiT を (CPU 退避せず) del して解放してから VAE decode する。--device cpu で --determinism
(同一プロセス 2 回) は RAM ~30GB になるので禁止 (プロセス跨ぎ --compare を使う)。

仕様の出典 (推測でない部分): diffusers_anima の pipeline_anima.py / sampling.py / sigma_schedules.py /
text_encoding.py / image_processing.py (研究機 models/anima/diffusers-anima-src)。
"""

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

FP16_MAX = 65504.0
SEED = 1234                      # 固定 seed (golden 専用。E-4 の 1000..1003 とは別)
PROMPT_ID = "p2"                 # E-1 の p2 (手・小物)
MODEL_KEY = "anima-base-v1.0"    # dollma_probe_anima.MODEL_SPECS のキー
DEFAULT_STEPS = 30               # steps/schedule/cfg のみ E-4 に揃えた (sampler・seed・dtype は別)。pipeline 既定は 32
DEFAULT_CFG = 4.0                # probe 既定 (カード推奨 4-5)
DEFAULT_SIZE = 1024
LATENT_CH = 16
VAE_SCALE = 8
SHIFT = 3.0                      # build_anima_pipeline の既定 scheduler (shift=3.0・num_train_timesteps=1000)
NUM_TRAIN_TIMESTEPS = 1000
CROP = 32
FULL_BUDGET = 160 * 1024 * 1024  # UNet golden と同じ 160MB
NEVER_CROP = {"vae_out", "latent_final", "vae_in_z"}


# ============================================================
# 純関数 (重み不要・selftest / pytest 対象)
# ============================================================
def _np_p999(abs_flat, q=99.9):
    """abs_flat: 1-D float32 numpy。2^25 要素を超える場合は等間隔間引きで近似 (sampled=True)。"""
    sampled = False
    if abs_flat.size > (1 << 25):
        step = int(np.ceil(abs_flat.size / float(1 << 25)))
        abs_flat = abs_flat[::step]
        sampled = True
    if abs_flat.size == 0:
        return 0.0, sampled
    k = int(np.ceil(abs_flat.size * q / 100.0)) - 1
    k = min(max(k, 0), abs_flat.size - 1)
    return float(np.partition(abs_flat, k)[k]), sampled


def act_stats(t, split_first_token=False):
    """活性値統計。max|x|・p99.9|x|・rms・FP16 余裕。NaN/Inf があれば nonfinite を立てる。

    split_first_token=True: [B, T, D] の T=0 とそれ以外を別記録 (Qwen3 の massive activation 対策)。
    """
    tf = t.detach().to(torch.float32)
    finite = bool(torch.isfinite(tf).all())
    a = tf.abs().reshape(-1)
    a_np = a.cpu().numpy()
    mx = float(a_np.max()) if a_np.size else 0.0
    p, sampled = _np_p999(a_np)
    out = {
        "shape": list(tf.shape),
        "max_abs": mx,
        "p999_abs": p,
        "rms": float(torch.sqrt((tf.double() ** 2).mean())) if tf.numel() else 0.0,
        "fp16_headroom": (FP16_MAX / mx) if mx > 0 else float("inf"),
        "fp16_overflow": bool(mx > FP16_MAX),
        "nonfinite": (not finite),
    }
    if sampled:
        out["p999_sampled"] = True
    if split_first_token and tf.dim() == 3 and tf.shape[1] >= 2:
        out["max_abs_pos0"] = float(tf[:, 0].abs().max())
        out["max_abs_rest"] = float(tf[:, 1:].abs().max())
    return out


def time_snr_shift(alpha, t):
    """sigma_schedules._time_snr_shift と同式 (alpha=1 は恒等)。"""
    if alpha == 1.0:
        return t
    return (t * alpha) / (1.0 + t * (alpha - 1.0))


def simple_sigmas(shift=SHIFT, steps=DEFAULT_STEPS, n_train=NUM_TRAIN_TIMESTEPS):
    """simple schedule の sigmas (長さ steps+1・末尾 0.0)。sigma_schedules.build_simple_sigmas 相当。

    base_sigmas = shift_fn(arange(1..n_train)/n_train) (昇順)。stride = n_train/steps として
    picked[i] = base_sigmas[-(1 + int(i*stride))] (降順に拾う)。
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    t = torch.arange(1, n_train + 1, dtype=torch.float32) / float(n_train)
    base = time_snr_shift(shift, t)
    stride = len(base) / float(steps)
    picked = [float(base[-(1 + int(i * stride))].item()) for i in range(steps)]
    picked.append(0.0)
    return torch.tensor(picked, dtype=torch.float32)


def cfg_combine(uncond, cond, g):
    """CFG: uncond + g * (cond - uncond) (sampling._predict_noise_cfg と同式)。"""
    return uncond + g * (cond - uncond)


def denoised_from_pred(x, sigma, noise_pred):
    """CONST (rectified flow) の x0 予測: x - sigma * pred (sampling._predict_denoised_const)。"""
    return x - sigma.float() * noise_pred


def euler_step(x, denoised, sigma, sigma_next):
    """sample_euler の 1 step。sigma_next == 0 なら denoised をそのまま返す。"""
    if float(sigma_next) == 0.0:
        return denoised
    d = (x - denoised) / sigma.to(x.dtype)
    dt = (sigma_next - sigma).to(x.dtype)
    return x + d * dt


def make_noise(seed, shape):
    """pipeline の初期 noise (CPU generator・fp32・randn)。"""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(tuple(shape), generator=g, dtype=torch.float32)


def denormalize_latents(x, mean, std):
    """decode_latents と同じ: latents * std + mean (5D [B,16,T,H,W])。"""
    m = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1, 1)
    s = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1, 1)
    return x * s + m


def crop_topleft(t, crop=CROP):
    """4D 以上の [..., H, W] を左上 crop x crop に切る。"""
    return t[..., :crop, :crop].contiguous()


def build_save_dict(tensors, never_crop=NEVER_CROP, budget=FULL_BUDGET, crop=CROP, croppable=None):
    """UNet golden と同じ保存規則。

    - 整数 tensor は <name>_i64 のみ。
    - float: f32 全保存。4D 以上で budget 超 かつ never_crop 外は左上クロップ (<name>_crop_*) + meta に元 shape。
      croppable (set) を渡すとその名前だけがクロップ対象 (末尾 2 軸が H,W の NCHW/NCTHW 専用・
      [B,heads,seq,dim] 等 hidden 軸を切る tensor を誤って切らない)。None なら従来どおり dim>=4 全部。
    - f16 版は |x|<=65504 のときだけ作る (超過は skipped_f16 に記録)。
    戻り値: (io_save, meta, skipped_f16, cropped)
    """
    io_save = OrderedDict()
    meta = {"crop": str(crop), "crop_origin": "top-left [..., :CROP, :CROP] (dim>=4 のみ)"}
    skipped_f16 = []
    cropped = []

    def add(name, t):
        vc = t.to(torch.float32).clone().contiguous()
        io_save[f"{name}_f32"] = vc
        if float(vc.abs().max()) <= FP16_MAX:
            io_save[f"{name}_f16"] = vc.to(torch.float16).clone().contiguous()
        else:
            skipped_f16.append(name)

    for k, v in tensors.items():
        if v.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool):
            io_save[f"{k}_i64"] = v.to(torch.int64).clone().contiguous()
            continue
        nbytes = v.numel() * 4
        if (k in never_crop or nbytes <= budget or v.dim() < 4
                or (croppable is not None and k not in croppable)):
            add(k, v)
        else:
            vc = crop_topleft(v, crop)
            add(f"{k}_crop", vc)
            meta[f"{k}_full_shape"] = str(list(v.shape))
            cropped.append((k, list(v.shape), list(vc.shape)))
    return io_save, meta, skipped_f16, cropped


def causal_conv3d_slice_index(pad_t2):
    """T=1 のとき効く時間核スライス index。左 zero pad = 2*pad_t なので index = 2*pad_t (= _padding[4])。"""
    return int(pad_t2)


def conv3d_to_conv2d_weight(weight5d, pad_t2):
    """conv3d weight [O,I,Kt,Kh,Kw] → conv2d weight [O,I,Kh,Kw] (T=1 の causal conv 用)。"""
    idx = causal_conv3d_slice_index(pad_t2)
    if idx >= weight5d.shape[2]:
        raise ValueError(f"時間核 index {idx} が Kt={weight5d.shape[2]} を超える")
    return weight5d[:, :, idx].contiguous()


def causal_conv3d_reference(x5, weight5d, bias, pad_thw):
    """参照: QwenImageCausalConv3d と同じ「時間は左のみ 2*pad_t の zero pad・空間は対称 pad」の conv3d。"""
    pt, ph, pw = pad_thw
    xp = F.pad(x5, (pw, pw, ph, ph, 2 * pt, 0))
    return F.conv3d(xp, weight5d, bias)


def causal_conv3d_t1_as_conv2d(x5, weight5d, bias, pad_thw, stride_hw=(1, 1)):
    """T=1 の x5 [B,C,1,H,W] に対する conv2d 版 (時間核の最終有効スライスのみ)。出力 [B,O,1,H',W']。"""
    if x5.shape[2] != 1:
        raise ValueError("T=1 専用")
    pt, ph, pw = pad_thw
    w2 = conv3d_to_conv2d_weight(weight5d, 2 * pt)
    x2 = F.pad(x5[:, :, 0], (pw, pw, ph, ph))
    return F.conv2d(x2, w2, bias, stride=stride_hw).unsqueeze(2)


def bitwise_equal(a, b):
    """dtype・shape・全バイト一致。NaN も bit で比べる。"""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def compare_tensor_dicts(da, db):
    """2 つの tensor dict の bit 一致。戻り: (all_equal, [不一致 key], [片方にしか無い key])。"""
    ka, kb = set(da), set(db)
    only = sorted(ka ^ kb)
    diff = [k for k in sorted(ka & kb) if not bitwise_equal(da[k], db[k])]
    return (not diff and not only), diff, only


def fp16_summary(activations):
    """活性値表から FP16 判定の要約 (max 上位・超過数・余裕 < 4 倍の段)。"""
    rows = [(k, v["max_abs"], v.get("max_abs_rest")) for k, v in activations.items()]
    rows.sort(key=lambda r: -r[1])
    over = [k for k, v in activations.items() if v["fp16_overflow"] or v["nonfinite"]]
    tight = [k for k, v in activations.items()
             if (not v["fp16_overflow"]) and v["fp16_headroom"] < 4.0]
    return {
        "top10_max_abs": [{"name": k, "max_abs": m, "max_abs_rest": r} for k, m, r in rows[:10]],
        "n_entries": len(rows),
        "fp16_overflow_or_nonfinite": over,
        "headroom_lt_4x": tight,
        "verdict_hint": ("FP16 不可の段あり (BF16/FP32 中間が必要)" if over
                         else ("FP16 可だが余裕 4 倍未満の段あり (要注意)" if tight else "全段 FP16 余裕 4 倍以上")),
    }


def set_fp32_ieee():
    """TF32 を無効化 (torch 2.11 は fp32_precision API・旧 allow_tf32 は非推奨 → フォールバック)。戻り: 使った方式。"""
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
        try:
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        except Exception:  # noqa: BLE001
            pass
        return "fp32_precision=ieee"
    except Exception:  # noqa: BLE001
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return "allow_tf32=False"


def group_of(key):
    """活性値表のキー ('phase/label...') → te / adapter / dit / vae。"""
    for part in key.split("/"):
        if part in ("te", "adapter", "dit", "vae"):
            return part
    return "other"


def fp16_summary_grouped(activations):
    groups = {}
    for k, v in activations.items():
        groups.setdefault(group_of(k), {})[k] = v
    return {g: fp16_summary(d) for g, d in groups.items()}


def running_to_stats(running):
    """running max (label → float) を活性値表の形式にする。"""
    out = {}
    for k, mx in running.items():
        out[f"allsteps/{k}"] = {"max_abs": mx, "fp16_headroom": (FP16_MAX / mx) if mx > 0 else float("inf"),
                                "fp16_overflow": bool(mx > FP16_MAX), "nonfinite": bool(mx != mx or mx == float("inf"))}
    return out


def evaluate_gates(sigma_check, vae_check, ctx_equal, denoised_ref_diff, vae_checked=True,
                   ctx_gate_name="b0_ctx_equals_pos_adapter_out"):
    """FAIL 条件 (exit≠0)。戻り: {name: {value, limit, pass}}。"""
    gates = {}
    if sigma_check is not None:
        gates["sigma_selfcheck"] = {"value": sigma_check, "limit": 1e-6, "pass": bool(sigma_check < 1e-6)}
    if vae_checked:
        gates["vae_conv2d_max_diff"] = {"value": vae_check["max_abs_diff"], "limit": 1e-4,
                                        "pass": bool(vae_check["max_abs_diff"] < 1e-4)}
        gates["vae_time_conv_calls"] = {"value": vae_check["time_conv_total_calls_in_t1_decode"], "limit": 0,
                                        "pass": bool(vae_check["time_conv_total_calls_in_t1_decode"] == 0)}
    gates[ctx_gate_name] = {"value": bool(ctx_equal), "limit": True, "pass": bool(ctx_equal)}
    if denoised_ref_diff is not None:
        gates["denoised_step0_vs_diffusers_anima"] = {"value": denoised_ref_diff, "limit": 1e-5,
                                                      "pass": bool(denoised_ref_diff < 1e-5)}
    return gates


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- A0' 拡張の純関数 ----
N_DIT_LAYERS = 28
A2_CAPTURE_BLOCKS = (0, 15, 25, 27)
DTYPES = {"fp32": ("float32", torch.float32), "bf16": ("bfloat16", torch.bfloat16)}


def validate_args(args):
    """引数の組合せ検査。戻り: エラー文字列 or None (main が ap.error へ渡す)。"""
    blocks = parse_capture_blocks(args.capture_blocks)
    if getattr(args, "determinism", False) and len(blocks) > 1:
        return ("--determinism と複数 block capture (a2 等) の同時指定は不可: 同一プロセス 2 回ダンプで"
                "tensors dict が 2 組 RAM に載り (21〜30GB 問題)・容量も膨らむ。プロセスを分けて --compare を使うこと")
    if getattr(args, "tf_bf16", False) and getattr(args, "dtype", "fp32") != "fp32":
        return "--tf-bf16 は --dtype fp32 の run に付ける (teacher-forcing は FP32 golden 上で bf16 block を通す)"
    if getattr(args, "logit_per_step", False):
        if getattr(args, "extra_hooks", False):
            return "--logit-per-step と --extra-hooks は併用不可 (SDPA を二重に包まないため。別 run にすること)"
        lb = getattr(args, "logit_block", 25)
        if lb < 0 or lb >= N_DIT_LAYERS:
            return f"--logit-block {lb} が範囲外 (0..{N_DIT_LAYERS - 1})"
    return None


CAPTURE_PHASES = ("cond", "uncond")
# 共通キー比較 (--compare --common) で uncond 走行と cond golden を比べるときの除外 (block 内部・cond/uncond で値が違う出力段)
UNCOND_COMPARE_EXCLUDES = (r"^dit_b\d+_", r"^dit_(norm_out|proj_out)_out")


def filter_excluded(d, patterns):
    """キー名が patterns (re.search) のどれかに当たるものを除いた dict と、除外したキー数を返す。"""
    import re
    rx = [re.compile(x) for x in patterns]
    kept = {k: v for k, v in d.items() if not any(r.search(k) for r in rx)}
    return kept, len(d) - len(kept)


def check_uncond_gates(cond, unc):
    """U1 ゲート (a)〜(d)。cond / unc = load_file した dict (保存キー = <name>_f32 / _i64 / _f16)。
    戻り: list of (gate, name, ok, detail)。キー欠落は FAIL (空一致を許さない)。"""
    res = []

    def eq(gate, name, a, b, label=""):
        if a is None or b is None:
            res.append((gate, name, False, "キー欠落 " + label))
        else:
            res.append((gate, name, bool(a.shape == b.shape and torch.equal(a, b)), label))

    for base in ("dit_out_step0_uncond", "denoised_step0", "denoised_last"):
        k = base + "_f32"
        eq("a", base, cond.get(k), unc.get(k))
    tr_c = sorted(k for k in cond if k.startswith("traj_x_") and k.endswith("_f32"))
    tr_u = sorted(k for k in unc if k.startswith("traj_x_") and k.endswith("_f32"))
    if not tr_c or tr_c != tr_u:
        res.append(("a", "traj_x_*", False, f"キー集合不一致/空 (cond {len(tr_c)} / uncond {len(tr_u)})"))
    else:
        for k in tr_c:
            eq("a", k, cond[k], unc[k])
    eq("b", "dit_b0_in_hidden (uncond vs cond)", unc.get("dit_b0_in_hidden_f32"), cond.get("dit_b0_in_hidden_f32"))
    eq("c", "dit_b0_in_ctx == neg_adapter_out_512", unc.get("dit_b0_in_ctx_f32"), unc.get("neg_adapter_out_512_f32"))
    # 補強: 他の捕捉 block (a2 = 15/25/27) の cross-attn 入力も neg adapter 出力と一致 (ctx は全 block 共通)・
    # neg adapter 出力そのものが cond 走行と bit 一致 (uncond の入力条件が同じ)
    for bi in (15, 25, 27):
        eq("c", f"dit_b{bi}_in_ctx == neg_adapter_out_512", unc.get(f"dit_b{bi}_in_ctx_f32"),
           unc.get("neg_adapter_out_512_f32"))
    eq("c", "neg_adapter_out_512 (uncond vs cond)", unc.get("neg_adapter_out_512_f32"),
       cond.get("neg_adapter_out_512_f32"))
    for base in ("dit_temb", "dit_embedded_timestep", "dit_rope_cos", "dit_rope_sin", "dit_time_proj", "dit_patch_embed_in"):
        k = base + "_f32"
        eq("d", base, cond.get(k), unc.get(k))
    return res


def cmd_check_uncond(cond_path, unc_path):
    from safetensors.torch import load_file
    res = check_uncond_gates(load_file(cond_path), load_file(unc_path))
    for gate, name, ok, detail in res:
        if not ok or not name.startswith("traj_x_"):
            print(f"[check-uncond] ({gate}) {'PASS' if ok else 'FAIL'} {name} {detail}")
    n_traj = sum(1 for r in res if r[1].startswith("traj_x_"))
    print(f"[check-uncond] (a) traj_x_* {n_traj} 本: {'PASS' if all(r[2] for r in res if r[1].startswith('traj_x_')) else 'FAIL'}")
    ok = all(r[2] for r in res)
    print("[check-uncond] ALL PASS" if ok else "[check-uncond] FAIL")
    return ok


def parse_capture_blocks(spec, n_layers=N_DIT_LAYERS):
    """--capture-blocks の文字列 → 昇順・重複なしの block index list。

    "a2" = A2_CAPTURE_BLOCKS。block0 は常に含める (ctx 一致ゲートが dit_b0_in_ctx を使うため)。
    範囲外・非整数は ValueError。"0" (既定) は従来どおり block0 のみ。
    """
    s = str(spec).strip().lower()
    if s == "a2":
        idx = list(A2_CAPTURE_BLOCKS)
    else:
        try:
            idx = [int(t) for t in s.split(",") if t.strip() != ""]
        except ValueError as e:
            raise ValueError(f"--capture-blocks は整数のカンマ区切りか 'a2': {spec!r}") from e
    for i in idx:
        if i < 0 or i >= n_layers:
            raise ValueError(f"block index {i} が範囲外 (0..{n_layers - 1})")
    return sorted(set(idx) | {0})


def attn_logit_extrema(q, k, scale=None, attn_mask=None, head_chunk=2):
    """attention logit (q·k^T * scale) の (max, min) を fp32 で返す (0 次元 tensor 2 つ・device 上)。

    q: [B,H,Lq,D] / k: [B,H,Lk,D] (SDPA と同じ配置)。scale=None は 1/sqrt(D) (SDPA 既定)。
    attn_mask: bool (True=参加) か加算型 float。bool で全 False の行は -inf/+inf 埋めになるので
    max/min は参加要素だけで取る。head を head_chunk 本ずつ処理してメモリを抑える。
    """
    d = q.shape[-1]
    sc = (1.0 / (d ** 0.5)) if scale is None else float(scale)
    mx = None
    mn = None
    for h0 in range(0, q.shape[1], head_chunk):
        qh = q[:, h0:h0 + head_chunk].to(torch.float32)
        kh = k[:, h0:h0 + head_chunk].to(torch.float32)
        lg = torch.matmul(qh, kh.transpose(-1, -2)) * sc
        if attn_mask is not None:
            m = attn_mask
            if m.dim() == 4 and m.shape[1] > 1:
                m = m[:, h0:h0 + head_chunk]
            if m.dtype == torch.bool:
                cmx = lg.masked_fill(~m, float("-inf")).amax()
                cmn = lg.masked_fill(~m, float("inf")).amin()
            else:
                lg = lg + m.to(torch.float32)
                cmx, cmn = lg.amax(), lg.amin()
        else:
            cmx, cmn = lg.amax(), lg.amin()
        mx = cmx if mx is None else torch.maximum(mx, cmx)
        mn = cmn if mn is None else torch.minimum(mn, cmn)
    return mx, mn


def logit_running_to_stats(logit):
    """Recorder.logit (label → [max_t, min_t, calls]) → (活性値表の running 辞書 label→max|logit|, meta 用)。"""
    running, info = {}, {}
    for lab, (mx, mn, calls) in logit.items():
        mxf, mnf = float(mx), float(mn)
        running[lab] = max(abs(mxf), abs(mnf))
        info[lab] = {"max": mxf, "min": mnf, "max_abs": max(abs(mxf), abs(mnf)), "calls": int(calls)}
    return running, info


# --logit-per-step (A2-P P6) の参照値: オフライン計算 (dollma_anima_a2_ruler.py・p1/ruler.json) と meta の running max
OFFLINE_B25_ATTN1_STEP0_COND = {"max": 216.1411, "argmax": (13, 1851, 64), "min": -14.3237}
GOLDEN_RUNNING_B25_ATTN1 = {"max": 216.7466, "min": -19.5520}     # 全 step・cond+uncond の running (meta attn_logit)
LOGIT_STEP_MATCH_RTOL = 1e-4                                      # ruler の LOGIT_MATCH_RTOL と同値
LOGIT_STEP_FILENAME = "anima_logit_per_step.json"
RULER_JSON_RELPATH = os.path.join("docs", "logs", "anima-a2", "prep", "p1", "ruler.json")


def load_offline_reference(ruler_path=None, const=None):
    """オフライン値を ruler.json (logit_b25_attn1) から読み、固定定数と照合して (参照 dict, 出所) を返す。

    ruler.json が無ければ固定定数を使う (出所 "constant")。ある場合に max/min/argmax が固定定数と食い違えば
    RuntimeError (どちらが正かを独断せず止める)。
    """
    const = OFFLINE_B25_ATTN1_STEP0_COND if const is None else const
    if ruler_path is None:
        ruler_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", RULER_JSON_RELPATH)
    if not os.path.isfile(ruler_path):
        return dict(const), "constant (ruler.json なし)"
    with open(ruler_path, encoding="utf-8") as f:
        lg = json.load(f).get("logit_b25_attn1") or {}
    if not lg:
        return dict(const), "constant (ruler.json に logit_b25_attn1 なし)"
    ok = (abs(lg["max"] - const["max"]) <= 1e-6 * abs(const["max"]) + 1e-4
          and abs(lg["min"] - const["min"]) <= 1e-6 * abs(const["min"]) + 1e-4
          and tuple(lg["argmax"]) == tuple(const["argmax"]))
    if not ok:
        raise RuntimeError(f"ruler.json のオフライン値 {lg.get('max')}/{lg.get('min')}/{lg.get('argmax')} が固定定数 "
                           f"{const} と食い違う。どちらが正か未確定のため停止 ({ruler_path})")
    return {"max": float(lg["max"]), "min": float(lg["min"]), "argmax": tuple(lg["argmax"])}, f"ruler.json ({ruler_path})"


def logit_condition_mismatches(cond):
    """実行条件 dict が golden の参照条件 (オフライン値の算出元) と違う項目を文字列 list で返す (空 = 一致)。"""
    want = {"seed": SEED, "prompt_id": PROMPT_ID, "size": DEFAULT_SIZE, "dtype": "fp32",
            "sigma_schedule": "simple", "device": "cuda*"}
    out = []
    for k in ("seed", "prompt_id", "size", "dtype", "sigma_schedule"):
        if cond.get(k) != want[k]:
            out.append(f"{k}={cond.get(k)!r} (golden は {want[k]!r})")
    if not str(cond.get("device", "")).startswith("cuda"):
        out.append(f"device={cond.get('device')!r} (golden は cuda)")
    return out


def attn_logit_extrema_pos(q, k, scale=None, attn_mask=None, head_chunk=2):
    """attn_logit_extrema の位置付き版。戻り: dict(max, min, argmax=(b,h,qi,ki), argmin=(b,h,qi,ki)) (python 値)。

    q: [B,H,Lq,D] / k: [B,H,Lk,D]。scale=None は 1/sqrt(D)。mask の扱いは attn_logit_extrema と同じ
    (bool は参加要素のみ・float は加算)。head の位置は全 head 中の index (chunk 開始位置を足す)。
    """
    d = q.shape[-1]
    sc = (1.0 / (d ** 0.5)) if scale is None else float(scale)
    best_mx, best_mn = (-float("inf"), None), (float("inf"), None)
    for h0 in range(0, q.shape[1], head_chunk):
        qh = q[:, h0:h0 + head_chunk].to(torch.float32)
        kh = k[:, h0:h0 + head_chunk].to(torch.float32)
        lg = torch.matmul(qh, kh.transpose(-1, -2)) * sc
        lo, hi = lg, lg
        if attn_mask is not None:
            m = attn_mask
            if m.dim() == 4 and m.shape[1] > 1:
                m = m[:, h0:h0 + head_chunk]
            if m.dtype == torch.bool:
                hi = lg.masked_fill(~m, float("-inf"))
                lo = lg.masked_fill(~m, float("inf"))
            else:
                lo = hi = lg + m.to(torch.float32)
        hc, lq, lk = lg.shape[1], lg.shape[2], lg.shape[3]
        for val_t, is_max in ((hi, True), (lo, False)):
            flat = val_t.reshape(-1)
            i = int(flat.argmax() if is_max else flat.argmin())
            v = float(flat[i])
            pos = (i // (hc * lq * lk), h0 + (i // (lq * lk)) % hc, (i // lk) % lq, i % lk)
            if is_max and v > best_mx[0]:
                best_mx = (v, pos)
            if (not is_max) and v < best_mn[0]:
                best_mn = (v, pos)
    return {"max": best_mx[0], "min": best_mn[0], "argmax": best_mx[1], "argmin": best_mn[1]}


class StepLogitProbe:
    """--logit-per-step 用: 指定 attention module (block25 attn1) の logit を step x cond/uncond ごとに記録する。

    F.scaled_dot_product_attention を包み (出力は元関数のまま返す = 数値不変)、module 実行中かつ tag 設定中だけ
    attn_logit_extrema_pos で max/min/位置を取る。tag = (step, "cond"|"uncond") は呼び出し側 (denoise loop) が設定する。
    """

    _active = None

    def __init__(self, module):
        self.module = module
        self.tag = None
        self.scope = False
        self.records = OrderedDict()      # (step, kind) -> dict(max, min, argmax, argmin, calls)
        self.orig = None
        self.handles = []

    def install(self):
        if self.orig is not None:
            return
        self.orig = F.scaled_dot_product_attention
        me, orig = self, self.orig

        def pre(mod, args):
            me.scope = True

        def post(mod, args, out):
            me.scope = False
        self.handles = [self.module.register_forward_pre_hook(pre), self.module.register_forward_hook(post)]

        def patched(*args, **kwargs):
            if me.scope and me.tag is not None:
                q = kwargs.get("query", args[0] if len(args) > 0 else None)
                k = kwargs.get("key", args[1] if len(args) > 1 else None)
                mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
                if q is not None and k is not None and q.dim() == 4:
                    me._add(attn_logit_extrema_pos(q.detach(), k.detach(), scale=kwargs.get("scale"), attn_mask=mask))
            return orig(*args, **kwargs)
        F.scaled_dot_product_attention = patched
        StepLogitProbe._active = self

    def _add(self, r):
        cur = self.records.get(self.tag)
        if cur is None:
            self.records[self.tag] = {**r, "calls": 1}
            return
        if r["max"] > cur["max"]:
            cur["max"], cur["argmax"] = r["max"], r["argmax"]
        if r["min"] < cur["min"]:
            cur["min"], cur["argmin"] = r["min"], r["argmin"]
        cur["calls"] += 1

    def uninstall(self):
        if self.orig is not None:
            F.scaled_dot_product_attention = self.orig
            self.orig = None
        for h in self.handles:
            h.remove()
        self.handles = []
        if StepLogitProbe._active is self:
            StepLogitProbe._active = None


def logit_per_step_report(records, block, n_steps, rtol=LOGIT_STEP_MATCH_RTOL, conditions=None, offline=None,
                          offline_source="constant"):
    """StepLogitProbe.records → json 用 dict。step0 cond とオフライン値 (216.1411) の直接比較を含む。

    check_step0_cond_vs_offline.state: "match" (max が許容内で一致) / "mismatch" (オフライン計算 RoPE/layout の誤りと読む) /
    "n/a" (block != 25 か step0 cond の記録なし)。overall_max は全 step・cond+uncond の最大 (所在)。
    """
    rows = []
    for (step, kind), r in records.items():
        rows.append({"step": int(step), "kind": kind, "max": r["max"], "argmax": list(r["argmax"]),
                     "min": r["min"], "argmin": list(r["argmin"]), "calls": r["calls"]})
    rows.sort(key=lambda x: (x["step"], 0 if x["kind"] == "cond" else 1))
    off = OFFLINE_B25_ATTN1_STEP0_COND if offline is None else offline
    rep = {"conditions": dict(conditions) if conditions is not None else None, "offline_source": offline_source,
           "block": int(block), "module": f"dit/block{block:02d}_attn1", "n_steps": int(n_steps),
           "position_format": "(batch, head, query, key)",
           "offline_reference": {"max": off["max"], "min": off["min"], "argmax": list(off["argmax"]),
                                 "position_format": "(head, query, key)"},
           "golden_running_reference": dict(GOLDEN_RUNNING_B25_ATTN1),
           "rtol": rtol, "rows": rows}
    chk = {"state": "n/a", "msg": "block != 25 か step0 cond の記録なし (オフライン値と比較できない)"}
    s0 = next((x for x in rows if x["step"] == 0 and x["kind"] == "cond"), None)
    mism = logit_condition_mismatches(conditions) if conditions is not None else ["実行条件が未記録"]
    if block == 25 and s0 is not None and mism:
        chk = {"state": "n/a", "msg": "実行条件が golden (オフライン値の算出元) と違うため固定値と比較しない: " + "; ".join(mism),
               "in_graph_max": s0["max"], "condition_mismatches": mism}
    elif block == 25 and s0 is not None:
        diff = s0["max"] - off["max"]
        ok = abs(diff) <= rtol * abs(off["max"])
        chk = {"state": "match" if ok else "mismatch", "in_graph_max": s0["max"], "offline_max": off["max"],
               "diff": diff, "in_graph_argmax": s0["argmax"],
               "position_match": tuple(s0["argmax"][1:]) == tuple(off["argmax"]),
               "msg": ("step0 cond の in-graph 最大がオフライン値と一致 = 216.7466 の所在は overall_max を読む" if ok else
                       "step0 cond がオフライン値と不一致 = オフライン計算 (RoPE 適用 / layout) の誤り (全体最大の所在によらず)")}
    rep["check_step0_cond_vs_offline"] = chk
    if rows:
        top = max(rows, key=lambda x: x["max"])
        rep["overall_max"] = {"step": top["step"], "kind": top["kind"], "max": top["max"], "argmax": top["argmax"],
                              "vs_golden_running_max": top["max"] - GOLDEN_RUNNING_B25_ATTN1["max"]}
        lo = min(rows, key=lambda x: x["min"])
        rep["overall_min"] = {"step": lo["step"], "kind": lo["kind"], "min": lo["min"], "argmin": lo["argmin"],
                              "vs_golden_running_min": lo["min"] - GOLDEN_RUNNING_B25_ATTN1["min"]}
    return rep


def check_logit_out_dir(out_dir):
    """--logit-per-step の出力先に既存 golden があれば理由文字列を返す (上書き防止・なければ None)。"""
    for fn in ("anima_io.safetensors", "anima_golden_meta.json"):
        if os.path.exists(os.path.join(out_dir, fn)):
            return (f"--logit-per-step / --capture-phase uncond の --out-dir に既存の {fn} がある ({out_dir})。既存 golden を上書きしないため"
                    "別ディレクトリを指定すること")
    return None


# ============================================================
# hook 記録器
# ============================================================
def _first_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    if hasattr(out, "sample"):
        return out.sample
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    return None


class Recorder:
    """forward hook で (a) 活性値統計 (phase 指定時のみ) と (b) テンソル捕捉 (capture 時のみ) を行う。"""

    def __init__(self):
        self.running_on = False
        self.running = {}            # label -> device scalar tensor (全 step の running max|x|)
        self.phase = None
        self.capture = False
        self.tensors = OrderedDict()
        self.stats = OrderedDict()
        self.handles = []
        self.call_counts = {}
        self.scope = None            # 実行中 attention の logit ラベル (scope hook が出入りで設定)
        self.logit = {}              # label -> [max_t, min_t, calls] (--extra-hooks のみ)

    def logit_active(self):
        """logit を記録すべき時 (全 step running 中か、phase 指定中)。"""
        return self.scope is not None and (self.running_on or self.phase is not None)

    def hook_sdpa_scope(self, module, label):
        """attention module の実行中だけ rec.scope=label にする (SdpaLogitProbe がラベルとして使う)。"""
        def pre(mod, args):
            self.scope = label

        def post(mod, args, out):
            self.scope = None
        self.handles.append(module.register_forward_pre_hook(pre))
        self.handles.append(module.register_forward_hook(post))

    def add_logit(self, label, mx, mn):
        cur = self.logit.get(label)
        if cur is None:
            self.logit[label] = [mx, mn, 1]
        else:
            cur[0] = torch.maximum(cur[0], mx)
            cur[1] = torch.minimum(cur[1], mn)
            cur[2] += 1

    def _record(self, label, t, split_first):
        if t is None or not t.is_floating_point():
            return
        if self.running_on:
            mx = t.detach().abs().max().float()
            prev = self.running.get(label)
            self.running[label] = mx if prev is None else torch.maximum(prev, mx)
        if self.phase is not None:
            self.stats[f"{self.phase}/{label}"] = act_stats(t, split_first_token=split_first)

    def hook_stats(self, module, label, split_first=False, index=0):
        """forward 出力 (tuple なら index 番目) の統計。"""
        def fn(mod, inp, out):
            if self.phase is None and not self.running_on:
                return
            if isinstance(out, (tuple, list)):
                t = out[index] if len(out) > index and isinstance(out[index], torch.Tensor) else None
            else:
                t = _first_tensor(out) if index == 0 else None
            self._record(label, t, split_first)
        self.handles.append(module.register_forward_hook(fn))

    def hook_stats_in(self, module, label, split_first=False):
        """forward 入力 (第 1 位置引数) の統計 (GELU 後 8192 幅・MLP down_proj 入力など)。"""
        def pre(mod, args):
            if self.phase is None and not self.running_on:
                return
            self._record(label, args[0] if args else None, split_first)
        self.handles.append(module.register_forward_pre_hook(pre))

    def hook_adaln_stats(self, module, label):
        """CosmosAdaLayerNormZero の shift/scale/gate を入力 (hidden, embedded_timestep, temb) から再計算して統計。"""
        def pre(mod, args):
            if self.phase is None and not self.running_on:
                return
            emb, temb = args[1], (args[2] if len(args) > 2 else None)
            e = mod.linear_2(mod.linear_1(mod.activation(emb)))
            if temb is not None:
                e = e + temb
            shift, scale, gate = e.chunk(3, dim=-1)
            self._record(f"{label}_shift", shift, False)
            self._record(f"{label}_scale", scale, False)
            self._record(f"{label}_gate", gate, False)
        self.handles.append(module.register_forward_pre_hook(pre))

    def hook_capture(self, module, names, pre_arg=None):
        """names: 出力 tensor 名 (tuple 出力なら複数)。pre_arg を与えると forward_pre_hook で位置引数を捕捉。"""
        if isinstance(names, str):
            names = [names]

        if pre_arg is not None:
            def pre(mod, args):
                if self.capture:
                    self.tensors[names[0]] = args[pre_arg].detach().clone().float().cpu()
            self.handles.append(module.register_forward_pre_hook(pre))
            return

        def fn(mod, inp, out):
            if not self.capture:
                return
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for n, o in zip(names, outs):
                if isinstance(o, torch.Tensor):
                    self.tensors[n] = o.detach().clone().float().cpu()
        self.handles.append(module.register_forward_hook(fn))

    def hook_count(self, module, label):
        self.call_counts.setdefault(label, 0)

        def pre(mod, args, kwargs=None):
            self.call_counts[label] += 1
        self.handles.append(module.register_forward_pre_hook(pre))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class SdpaLogitProbe:
    """--extra-hooks 用: F.scaled_dot_product_attention を包んで attention logit の max/min を記録する。

    出力は元の関数をそのまま返すので数値に影響しない (副作用は rec.logit への記録のみ)。
    rec.logit_active() が False (scope 外・phase/running 外) の呼び出しは素通し。
    呼び出しが 1 回も捕捉できなかった場合は呼び出し側が警告する (dispatch 経路が SDPA でない場合)。
    """

    _active = None

    def __init__(self, rec):
        self.rec = rec
        self.orig = None

    def install(self):
        if self.orig is not None:
            return
        self.orig = F.scaled_dot_product_attention
        rec, orig = self.rec, self.orig

        def patched(*args, **kwargs):
            if rec.logit_active():
                q = kwargs.get("query", args[0] if len(args) > 0 else None)
                k = kwargs.get("key", args[1] if len(args) > 1 else None)
                mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
                if q is not None and k is not None and q.dim() == 4:
                    mx, mn = attn_logit_extrema(q.detach(), k.detach(), scale=kwargs.get("scale"), attn_mask=mask)
                    rec.add_logit(rec.scope, mx, mn)
            return orig(*args, **kwargs)
        F.scaled_dot_product_attention = patched
        SdpaLogitProbe._active = self

    def uninstall(self):
        if self.orig is not None:
            F.scaled_dot_product_attention = self.orig
            self.orig = None
        if SdpaLogitProbe._active is self:
            SdpaLogitProbe._active = None


def uninstall_sdpa_probe():
    """異常終了時の後始末 (run_dump の finally から呼ぶ・冪等)。"""
    if SdpaLogitProbe._active is not None:
        SdpaLogitProbe._active.uninstall()
    if StepLogitProbe._active is not None:
        StepLogitProbe._active.uninstall()


def register_block_capture(rec, b, bi, extra, prefix=None):
    """DiT block b (index bi) の tensor 捕捉 hook。bi=0・extra=False は従来の dit_b0_* と同一 (名前・順序)。

    extra=True の追加分: adaLN-LoRA 中間 / to_q,k,v / norm_q,k / P·V / ff pre-GELU。
    """
    p = prefix if prefix is not None else f"dit_b{bi}"
    rec.hook_capture(b, f"{p}_in_hidden", pre_arg=0)
    rec.hook_capture(b, f"{p}_in_ctx", pre_arg=1)
    rec.hook_capture(b.norm1, [f"{p}_norm1_mod", f"{p}_norm1_gate"])
    rec.hook_capture(b.attn1, f"{p}_attn1_out")
    rec.hook_capture(b.norm2, [f"{p}_norm2_mod", f"{p}_norm2_gate"])
    rec.hook_capture(b.attn2, f"{p}_attn2_out")
    rec.hook_capture(b.norm3, [f"{p}_norm3_mod", f"{p}_norm3_gate"])
    rec.hook_capture(b.ff, f"{p}_ff_out")
    rec.hook_capture(b, f"{p}_out")
    if not extra:
        return
    for nm in ("norm1", "norm2", "norm3"):
        rec.hook_capture(getattr(b, nm).linear_1, f"{p}_{nm}_lora_mid")
    for an in ("attn1", "attn2"):
        amod = getattr(b, an)
        rec.hook_capture(amod.to_q, f"{p}_{an}_q")
        rec.hook_capture(amod.to_k, f"{p}_{an}_k")
        rec.hook_capture(amod.to_v, f"{p}_{an}_v")
        rec.hook_capture(amod.norm_q, f"{p}_{an}_q_normed")
        rec.hook_capture(amod.norm_k, f"{p}_{an}_k_normed")
        rec.hook_capture(amod.to_out[0], f"{p}_{an}_pv", pre_arg=0)
    rec.hook_capture(b.ff.net[0].proj, f"{p}_ff_pre_gelu")


def cast_floats(obj, dtype):
    """args / kwargs 内の浮動小数 tensor だけ dtype へキャスト (tuple/list/dict は再帰・他はそのまま)。"""
    if isinstance(obj, torch.Tensor):
        return obj.to(dtype) if obj.is_floating_point() else obj
    if isinstance(obj, tuple):
        return tuple(cast_floats(o, dtype) for o in obj)
    if isinstance(obj, list):
        return [cast_floats(o, dtype) for o in obj]
    if isinstance(obj, dict):
        return {k: cast_floats(v, dtype) for k, v in obj.items()}
    return obj


def make_tf_block_copy(block, dtype=torch.bfloat16):
    """teacher-forcing 用: block の deepcopy を dtype へ変換し、全 submodule の hook を剥がして返す。
    (deepcopy は hook 辞書も複製するので、元 block の捕捉 hook が複製側で fp32 名を上書きしないよう必ず剥がす)"""
    import copy
    c = copy.deepcopy(block)
    for m in c.modules():
        m._forward_hooks.clear()
        m._forward_pre_hooks.clear()
        m._forward_hooks_with_kwargs.clear()
        m._forward_pre_hooks_with_kwargs.clear()
        m._forward_hooks_always_called.clear()
    return c.to(dtype).eval()


# CosmosTransformer3DModel は block を位置引数 (hidden, ctx, embedded_timestep, temb, image_rotary_emb, extra_pos_emb, mask) で呼ぶ
TF_ROPE_ARG_IDX = 4


def register_tf_bf16(rec, blocks, capture_blocks, extra, tf_copies, dtype=torch.bfloat16):
    """--tf-bf16: bf16 teacher-forcing 物差し (A2 の bf16 閾値用・block 間で誤差が累積しない)。

    FP32 run の各 capture block について、その block の入力 (args/kwargs の浮動小数 tensor) を bf16 にキャストして
    bf16 コピーの block を単独に通し、出力等を dit_b{N}_tfbf16_* で保存する (fp32 の次 block 入力は fp32 のまま)。
    捕捉は rec.capture 中 (step0 cond) のみ。tf_copies に bf16 コピーを積む (呼び出し側が解放する)。
    rope (位置引数 TF_ROPE_ARG_IDX / kwarg image_rotary_emb) の cos/sin は FP32 のまま渡す
    (diffusers の bf16 実走でも cos/sin は fp32 で x.float()*cos・自作 rope_apply も FP32 表 = 物差しに無い丸めを足さない)。
    戻り値: tf hook の handle 列 (step0 捕捉後に remove して tf_copies を解放できるように)。
    """
    tf_handles = []
    for bi in capture_blocks:
        blk = blocks[bi]
        cp = make_tf_block_copy(blk, dtype)
        tf_copies.append(cp)
        register_block_capture(rec, cp, bi, extra, prefix=f"dit_b{bi}_tfbf16")

        def fn(mod, args, kwargs, out, cp=cp):
            if not rec.capture:
                return None
            a = tuple(o if i == TF_ROPE_ARG_IDX else cast_floats(o, dtype) for i, o in enumerate(args))
            kw = {k: (v if k == "image_rotary_emb" else cast_floats(v, dtype)) for k, v in kwargs.items()}
            with torch.no_grad():
                cp(*a, **kw)
            return None
        h = blk.register_forward_hook(fn, with_kwargs=True)
        rec.handles.append(h)
        tf_handles.append(h)
    return tf_handles


def register_extra_stats(rec, blocks, ad, core):
    """--extra-hooks: 未測定段の統計 hook + attention logit の scope hook (活性値表へ)。"""
    for i, b in enumerate(blocks):
        pre = f"dit/block{i:02d}"
        for an in ("attn1", "attn2"):
            amod = getattr(b, an)
            rec.hook_stats(amod.to_q, f"{pre}_{an}_to_q")
            rec.hook_stats(amod.to_k, f"{pre}_{an}_to_k")
            rec.hook_stats(amod.to_v, f"{pre}_{an}_to_v")
            rec.hook_stats_in(amod.to_out[0], f"{pre}_{an}_pv")          # P·V 出力 (to_out 前)
            rec.hook_sdpa_scope(amod, f"{pre}_{an}_logit")
        rec.hook_stats(b.ff.net[0].proj, f"{pre}_ff_pre_gelu")           # GELU 前 8192 幅
        for nm in ("norm1", "norm2", "norm3"):
            rec.hook_stats(getattr(b, nm).linear_1, f"{pre}_{nm}_lora_mid")   # AdaLN-LoRA 中間 256
    rec.hook_stats(core.norm_out.linear_1, "dit/norm_out_lora_mid")
    for i, b in enumerate(ad.blocks):
        pre = f"adapter/block{i}"
        for an, tag in (("self_attn", "self"), ("cross_attn", "cross")):
            amod = getattr(b, an)
            rec.hook_stats(amod.q_proj, f"{pre}_{tag}_q")
            rec.hook_stats(amod.k_proj, f"{pre}_{tag}_k")
            rec.hook_stats(amod.v_proj, f"{pre}_{tag}_v")
            rec.hook_stats_in(amod.o_proj, f"{pre}_{tag}_pv")
            rec.hook_sdpa_scope(amod, f"{pre}_{tag}_logit")
        rec.hook_stats(b.mlp[0], f"{pre}_mlp_pre_gelu")


def register_adapter_capture(rec, ad):
    """--extra-hooks: adapter 内部の tensor 捕捉 (pos encode のみ capture=True・小さい)。"""
    for i, b in enumerate(ad.blocks):
        for an, tag in (("self_attn", "self"), ("cross_attn", "cross")):
            amod = getattr(b, an)
            rec.hook_capture(amod.q_proj, f"adapter_pos_b{i}_{tag}_q")
            rec.hook_capture(amod.k_proj, f"adapter_pos_b{i}_{tag}_k")
            rec.hook_capture(amod.v_proj, f"adapter_pos_b{i}_{tag}_v")
        rec.hook_capture(b.mlp[0], f"adapter_pos_b{i}_mlp_pre_gelu")


# ============================================================
# VAE: causal conv3d → T=1 conv2d 置換
# ============================================================
class vae_t1_conv2d_patch:
    """with 文の間、vae 内の全 QwenImageCausalConv3d.forward を T=1 conv2d 版に差し替える。"""

    def __init__(self, vae):
        self.vae = vae
        self.saved = []

    def __enter__(self):
        for m in self.vae.modules():
            if type(m).__name__ != "QwenImageCausalConv3d":
                continue
            pad = m._padding  # (w_l, w_r, h_t, h_b, 2*pad_t, 0)
            pad_thw = (pad[4] // 2, pad[2], pad[0])
            stride_hw = (m.stride[1], m.stride[2])

            def make(mod, pad_thw=pad_thw, stride_hw=stride_hw):
                def fwd(x, cache_x=None):
                    return causal_conv3d_t1_as_conv2d(x, mod.weight, mod.bias, pad_thw, stride_hw)
                return fwd
            self.saved.append((m, m.__dict__.get("forward")))
            m.forward = make(m)
        return self

    def __exit__(self, *exc):
        for m, old in self.saved:
            if old is None:
                m.__dict__.pop("forward", None)
            else:
                m.forward = old
        self.saved = []


# ============================================================
# selftest (重み不要)
# ============================================================
def selftest():
    fails = []

    def check(name, cond):
        print(f"[selftest] {'PASS' if cond else 'FAIL'} {name}")
        if not cond:
            fails.append(name)

    g = torch.Generator().manual_seed(0)

    # --- 活性値統計 ---
    x = torch.randn(1, 8, 16, generator=g)
    x[0, 0, 0] = 1000.0
    s = act_stats(x, split_first_token=True)
    check("act_stats max_abs", abs(s["max_abs"] - 1000.0) < 1e-3)
    check("act_stats pos0/rest 分離", s["max_abs_pos0"] == 1000.0 and s["max_abs_rest"] < 10.0)
    check("act_stats p999 <= max", s["p999_abs"] <= s["max_abs"])
    check("act_stats fp16_headroom", abs(s["fp16_headroom"] - FP16_MAX / 1000.0) < 1e-3)
    big = torch.zeros(4)
    big[0] = 70000.0
    check("act_stats fp16_overflow", act_stats(big)["fp16_overflow"])
    nf = torch.tensor([1.0, float("nan")])
    check("act_stats nonfinite", act_stats(nf)["nonfinite"])
    # p99.9: 1..1000 の abs → ceil(1000*.999)-1 = 998 番目 → 999.0
    check("p999 index", _np_p999(np.arange(1, 1001, dtype=np.float32))[0] == 999.0)

    # --- crop / save dict ---
    big4 = torch.randn(1, 2, 64, 64, generator=g)
    sd, meta, sk, cr = build_save_dict({"a": big4, "b": big4}, never_crop={"b"}, budget=1024, crop=8)
    check("crop 対象は _crop_f32", "a_crop_f32" in sd and sd["a_crop_f32"].shape == (1, 2, 8, 8))
    check("crop meta に元 shape", meta.get("a_full_shape") == "[1, 2, 64, 64]")
    check("never_crop は full", "b_f32" in sd and sd["b_f32"].shape == (1, 2, 64, 64))
    check("左上クロップの値一致", torch.equal(sd["a_crop_f32"], big4[..., :8, :8]))
    v3 = torch.randn(1, 4, 4, generator=g) * 1e6
    sd3, _, sk3, _ = build_save_dict({"c": v3})
    check("FP16 範囲外は f16 省略", "c_f32" in sd3 and "c_f16" not in sd3 and sk3 == ["c"])
    ids = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    sdi, _, _, _ = build_save_dict({"ids": ids})
    check("整数は _i64 のみ", list(sdi.keys()) == ["ids_i64"])

    # --- sigmas ---
    sg = simple_sigmas(3.0, 30)
    check("sigmas 長さ 31・末尾 0", sg.shape == (31,) and float(sg[-1]) == 0.0)
    check("sigmas[0]=1.0 (t=1 は shift 不変)", abs(float(sg[0]) - 1.0) < 1e-6)
    check("sigmas 単調減少", bool((sg[1:] < sg[:-1]).all()))
    check("shift=1 は一様", abs(float(simple_sigmas(1.0, 4)[1]) - 0.75) < 1e-6)
    # shift 式: t=0.5, alpha=3 → 1.5/(1+1.0)=0.75
    check("time_snr_shift 値", abs(float(time_snr_shift(3.0, torch.tensor(0.5))) - 0.75) < 1e-7)

    # --- Euler / CFG ---
    xx = torch.randn(1, 16, 1, 4, 4, generator=g)
    pred = torch.randn_like(xx)
    s0, s1 = torch.tensor(0.8), torch.tensor(0.6)
    den = denoised_from_pred(xx, s0, pred)
    x1 = euler_step(xx, den, s0, s1)
    # 理想: x1 = x - (s0 - s1) * pred
    check("euler_step = x - (s0-s1)*pred", torch.allclose(x1, xx - (s0 - s1) * pred, atol=1e-6))
    check("最終 step は denoised", torch.equal(euler_step(xx, den, s0, torch.tensor(0.0)), den))
    check("cfg g=1 は cond", torch.allclose(cfg_combine(xx, pred, 1.0), pred, atol=1e-6))
    check("cfg g=0 は uncond", torch.allclose(cfg_combine(xx, pred, 0.0), xx, atol=1e-6))

    # --- noise 決定性 ---
    n1 = make_noise(SEED, (1, 16, 1, 8, 8))
    n2 = make_noise(SEED, (1, 16, 1, 8, 8))
    check("noise 同 seed bit 一致", bitwise_equal(n1, n2))
    check("noise 別 seed 不一致", not bitwise_equal(n1, make_noise(SEED + 1, (1, 16, 1, 8, 8))))

    # --- 逆正規化 ---
    z = torch.zeros(1, 2, 1, 2, 2)
    dz = denormalize_latents(z, [1.0, 2.0], [3.0, 4.0])
    check("denormalize: 0*std+mean", torch.equal(dz[0, :, 0, 0, 0], torch.tensor([1.0, 2.0])))

    # --- conv3d → conv2d (T=1) ---
    ok_all = True
    maxerr = 0.0
    for (ci, co, k, p) in [(4, 6, (3, 3, 3), (1, 1, 1)), (4, 5, (1, 1, 1), (0, 0, 0)), (3, 3, (3, 1, 1), (1, 0, 0))]:
        conv = torch.nn.Conv3d(ci, co, k)
        conv.weight.data = torch.randn(conv.weight.shape, generator=g)
        conv.bias.data = torch.randn(conv.bias.shape, generator=g)
        xin = torch.randn(1, ci, 1, 9, 7, generator=g)
        ref = causal_conv3d_reference(xin, conv.weight, conv.bias, p)
        got = causal_conv3d_t1_as_conv2d(xin, conv.weight, conv.bias, p)
        e = float((ref - got).abs().max())
        maxerr = max(maxerr, e)
        ok_all = ok_all and ref.shape == got.shape and e < 1e-5
    check(f"causal conv3d(T=1) == conv2d 最終スライス (max err {maxerr:.2e})", ok_all)
    check("スライス index は 2*pad_t", causal_conv3d_slice_index(2) == 2)
    wt = torch.randn(2, 3, 3, 3, 3, generator=g)
    check("conv3d_to_conv2d_weight は最終スライス", torch.equal(conv3d_to_conv2d_weight(wt, 2), wt[:, :, 2]))
    try:
        conv3d_to_conv2d_weight(torch.randn(2, 3, 1, 3, 3), 2)
        check("核が小さすぎる時は ValueError", False)
    except ValueError:
        check("核が小さすぎる時は ValueError", True)
    # T=1 以外は拒否
    try:
        causal_conv3d_t1_as_conv2d(torch.randn(1, 3, 2, 4, 4), wt, None, (1, 1, 1))
        check("T!=1 は ValueError", False)
    except ValueError:
        check("T!=1 は ValueError", True)

    # --- bit 比較 ---
    a = torch.randn(10, generator=g)
    b = a.clone()
    check("bitwise_equal 同一", bitwise_equal(a, b))
    b[3] = torch.nextafter(b[3], torch.tensor(1e9))
    check("bitwise_equal 1ulp 差を検出", not bitwise_equal(a, b))
    nan1 = torch.tensor([float("nan")])
    check("bitwise_equal NaN 同 bit は一致", bitwise_equal(nan1, nan1.clone()))
    eq, diff, only = compare_tensor_dicts({"x": a, "y": a}, {"x": a.clone(), "z": a})
    check("compare_tensor_dicts: 片側のみ検出", (not eq) and only == ["y", "z"] and diff == [])

    # --- fp16_summary ---
    act = {"a": {"max_abs": 100.0, "fp16_headroom": 655.04, "fp16_overflow": False, "nonfinite": False},
           "b": {"max_abs": 30000.0, "fp16_headroom": 2.18, "fp16_overflow": False, "nonfinite": False}}
    fs = fp16_summary(act)
    check("fp16_summary: 余裕 4 倍未満を列挙", fs["headroom_lt_4x"] == ["b"] and fs["top10_max_abs"][0]["name"] == "b")
    act["c"] = {"max_abs": 7e4, "fp16_headroom": 0.9, "fp16_overflow": True, "nonfinite": False}
    check("fp16_summary: 超過を列挙", fp16_summary(act)["fp16_overflow_or_nonfinite"] == ["c"])

    print("[selftest] ALL PASS" if not fails else f"[selftest] {len(fails)} FAIL: {fails}")
    return not fails


# ============================================================
# 実走 (研究機・anima venv)
# ============================================================
def _fmt(x):
    return f"{x:.4g}"


def run_dump(args, out_io_path):
    """1 回分のダンプ。戻り: (tensors dict (保存前の生), meta dict)。
    終了時に pipe を確実に解放 (gc + empty_cache)。--determinism の 2 回目ロードが OOM しないように。"""
    try:
        return _run_dump_impl(args, out_io_path)
    finally:
        uninstall_sdpa_probe()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _free_memory():
    """参照を消した後に呼ぶ: gc + CUDA キャッシュ解放。(CPU へ退避すると RAM を食う → 参照削除で解放する)"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_dump_impl(args, out_io_path):
    import dollma_probe_anima as P
    import dollma_eval_image_grid as G
    from diffusers_anima.pipelines.anima import text_encoding as TE
    from diffusers_anima.pipelines.anima.sigma_schedules import build_sampling_sigmas
    from diffusers_anima.pipelines.anima.sampling import _predict_denoised_const

    torch.set_grad_enabled(False)
    device = args.device
    if device.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        tf32_mode = set_fp32_ieee()
    else:
        tf32_mode = "cpu"
    torch.backends.cudnn.benchmark = False

    prompt = P.build_prompt(MODEL_KEY, args.prompt_id, G.PROMPTS)
    negative = P.build_negative(MODEL_KEY, args.prompt_id, G.PROMPTS)
    ckpt = P.MODEL_SPECS[MODEL_KEY]["ckpt"]
    for p in (ckpt, P.TE_PATH, P.VAE_PATH, P.TOKENIZER_DIR):
        if not os.path.exists(p):
            raise FileNotFoundError(f"必要資産が無い: {p}")

    dtype_name, model_dtype = DTYPES[getattr(args, "dtype", "fp32")]
    is_bf16 = model_dtype == torch.bfloat16
    capture_blocks = parse_capture_blocks(getattr(args, "capture_blocks", "0"))
    extra = bool(getattr(args, "extra_hooks", False))
    tf_bf16 = bool(getattr(args, "tf_bf16", False))

    t0 = time.time()
    pipe = P.load_anima_pipe(ckpt, device=device, dtype=dtype_name)
    tr, te, vae, tok = pipe.transformer, pipe.text_encoder, pipe.vae, pipe.prompt_tokenizer
    scheduler = pipe.scheduler
    # pipe 自体が tr/te/vae を保持するので、必要物 (scheduler) を取り出して pipe を手放す (後段の del で実際に解放される)
    del pipe
    for m in (tr, te, vae):
        m.eval()
    load_sec = time.time() - t0
    print(f"[golden] ロード {load_sec:.1f}s device={device} dtype={dtype_name} "
          f"capture_blocks={capture_blocks} extra_hooks={extra}")

    rec = Recorder()
    tensors = OrderedDict()
    core = tr.core
    blocks = core.transformer_blocks

    # ---- 統計 hook ----
    for i, layer in enumerate(te.layers):
        rec.hook_stats(layer, f"te/layer{i:02d}", split_first=True)
        rec.hook_stats_in(layer.mlp.down_proj, f"te/layer{i:02d}_mlp_down_in", split_first=True)
    rec.hook_stats(te.norm, "te/final_norm", split_first=True)
    ad = tr.llm_adapter
    for i, b in enumerate(ad.blocks):
        rec.hook_stats(b, f"adapter/block{i}")
        rec.hook_stats_in(b.mlp[2], f"adapter/block{i}_mlp2_in")
    rec.hook_stats(ad, "adapter/out")
    for i, b in enumerate(blocks):
        rec.hook_stats(b, f"dit/block{i:02d}_out")
        rec.hook_stats(b.attn1, f"dit/block{i:02d}_attn1")
        rec.hook_stats(b.attn2, f"dit/block{i:02d}_attn2")
        rec.hook_stats(b.ff, f"dit/block{i:02d}_ff")
        rec.hook_stats_in(b.ff.net[2], f"dit/block{i:02d}_ff_down_in")      # GELU 後 8192 幅
        for nm in ("norm1", "norm2", "norm3"):
            nmod = getattr(b, nm)
            rec.hook_stats(nmod, f"dit/block{i:02d}_{nm}_mod", index=0)     # 変調後の入力
            rec.hook_adaln_stats(nmod, f"dit/block{i:02d}_{nm}")            # shift/scale/gate
        for an in ("attn1", "attn2"):
            amod = getattr(b, an)
            rec.hook_stats(amod.norm_q, f"dit/block{i:02d}_{an}_q_normed")
            rec.hook_stats(amod.norm_k, f"dit/block{i:02d}_{an}_k_normed")
    rec.hook_stats(core.time_embed, "dit/temb", index=0)
    rec.hook_stats(core.time_embed, "dit/embedded_timestep", index=1)
    rec.hook_stats(core.patch_embed, "dit/patch_embed")
    rec.hook_stats(core.norm_out, "dit/norm_out")
    rec.hook_stats(core.proj_out, "dit/proj_out")
    rec.hook_stats(vae.decoder.mid_block, "vae/mid_block")
    for name, m in vae.decoder.named_modules():
        tn = type(m).__name__
        if tn == "QwenImageResidualBlock" or (name.endswith((".conv1", ".conv2")) and "resnets" in name) \
                or (name.endswith((".conv1", ".conv2")) and "mid_block" in name):
            rec.hook_stats(m, f"vae/{name}")
    for i, ub in enumerate(vae.decoder.up_blocks):
        rec.hook_stats(ub, f"vae/up_block{i}")
    rec.hook_stats(vae.decoder.conv_out, "vae/conv_out")
    # 上の for ループ変数が最後の TE layer / DiT block / adapter block 等を保持して解放を妨げるので手放す
    layer = b = nmod = amod = ub = m = None

    probe = None
    if extra:
        register_extra_stats(rec, blocks, ad, core)
        register_adapter_capture(rec, ad)
        probe = SdpaLogitProbe(rec)
        probe.install()
    step_probe = None
    if getattr(args, "logit_per_step", False):
        step_probe = StepLogitProbe(blocks[args.logit_block].attn1)
        step_probe.install()

    # ---- 捕捉 hook (step0 cond のときだけ capture=True) ----
    # 従来 (capture_blocks=[0]・extra なし) は旧コードと同じ名前・同じ登録順 (出力 bit 不変)。
    rec.hook_capture(core.patch_embed, "dit_patch_embed_in", pre_arg=0)
    rec.hook_capture(core.patch_embed, "dit_patch_embed_out")
    rec.hook_capture(core.rope, ["dit_rope_cos", "dit_rope_sin"])
    rec.hook_capture(core.time_embed.time_proj, "dit_time_proj")
    rec.hook_capture(core.time_embed, ["dit_temb", "dit_embedded_timestep"])
    for bi in capture_blocks:
        register_block_capture(rec, blocks[bi], bi, extra)
    rec.hook_capture(core.norm_out, "dit_norm_out_out")
    rec.hook_capture(core.proj_out, "dit_proj_out_out")
    tf_copies = []
    tf_handles = []
    if tf_bf16:
        tf_handles = register_tf_bf16(rec, blocks, capture_blocks, extra, tf_copies)

    # ---- 1. tokens / TE / adapter ----
    def encode(text, tag, capture):
        tk = tok.tokenize_with_weights(text)
        qwen_ids = [t for t, _ in tk["qwen3_06b"][0]]
        t5_ids_l = [t for t, _ in tk["t5xxl"][0]]
        tensors[f"{tag}_qwen_ids"] = torch.tensor(qwen_ids, dtype=torch.int64).unsqueeze(0)
        tensors[f"{tag}_t5_ids"] = torch.tensor(t5_ids_l, dtype=torch.int64).unsqueeze(0)
        rec.phase = f"te_{tag}"
        rec.capture = capture
        h, t5_ids, t5_w = TE.prepare_condition_inputs(
            tok, te, [text], execution_device=device, model_dtype=model_dtype)
        tensors[f"{tag}_te_last_hidden"] = h.float().cpu()
        tensors[f"{tag}_t5_weights"] = t5_w.float().cpu()
        rec.phase = f"adapter_{tag}"
        cond = TE.build_condition(tr, qwen_hidden=h, t5_ids=t5_ids, t5_weights=t5_w)
        tensors[f"{tag}_adapter_out_512"] = cond.float().cpu()
        # pad 前の adapter 出力 (T5 長): 先頭 n 行 (n = T5 token 数) を明示保存
        n = t5_ids.shape[1]
        tensors[f"{tag}_adapter_out_unpadded"] = cond[:, :n].float().cpu()
        rec.phase = None
        rec.capture = False
        return cond, len(qwen_ids), len(t5_ids_l)

    # TE の layer0 / 最終層出力 (pos のみ)
    rec.hook_capture(te.layers[0], "te_pos_layer0_out")
    rec.hook_capture(te.layers[len(te.layers) - 1], "te_pos_layer_last_out")
    rec.hook_capture(ad, "adapter_pos_out_raw")
    pos_cond, n_qwen_pos, n_t5_pos = encode(prompt, "pos", True)
    for k in ("te_pos_layer0_out", "te_pos_layer_last_out", "adapter_pos_out_raw"):
        if k in rec.tensors:
            tensors[k] = rec.tensors.pop(k)
    neg_cond, n_qwen_neg, n_t5_neg = encode(negative, "neg", False)
    print(f"[golden] tokens: pos qwen={n_qwen_pos} t5={n_t5_pos} / neg qwen={n_qwen_neg} t5={n_t5_neg}")
    # TE は以後不要: CPU 退避せず参照を消して解放 (encode クロージャ内の te も del で cell が空になる)
    del te
    _free_memory()
    ctx_equal = None        # step0 の dit_b0_in_ctx == pos_adapter_out_512 を後で判定

    # ---- 2. sigmas / noise ----
    height = width = args.size
    lh, lw = height // VAE_SCALE, width // VAE_SCALE
    sigmas = build_sampling_sigmas(scheduler, num_inference_steps=args.steps,
                                   sigma_schedule=args.sigma_schedule, device="cpu").float()
    sigma_check = None
    if args.sigma_schedule == "simple":
        mine = simple_sigmas(float(scheduler.config.shift), args.steps,
                             int(scheduler.config.num_train_timesteps))
        sigma_check = float((mine - sigmas).abs().max())
        print(f"[golden] sigmas: diffusers_anima と自前 simple_sigmas の max差 = {sigma_check:.2e}")
    tensors["sched_sigmas"] = sigmas
    noise = make_noise(args.seed, (1, LATENT_CH, 1, lh, lw))
    tensors["input_noise"] = noise
    x = (noise * sigmas[0]).to(device)
    n_steps = args.steps if args.denoise == "full" else 1
    last_idx = n_steps - 1

    capture_phase = getattr(args, "capture_phase", "cond")

    def harvest_capture():
        """捕捉 hook が貯めた tensor を tensors へ移し、tf bf16 コピーを解放する (捕捉 forward 直後に 1 回)。"""
        for k, v in rec.tensors.items():
            tensors[k] = v
        rec.tensors.clear()
        # tf bf16 コピーは step0 の捕捉にしか使わない → 以降の step の VRAM を従来どおりに戻す
        for h in tf_handles:
            h.remove()
        tf_copies.clear()
        _free_memory()

    # ---- 3. denoise loop ----
    def dit(xin, sigma, cond, phase, capture):
        rec.phase = phase
        rec.capture = capture
        ts = sigma.to(device=device, dtype=torch.float32).reshape(1)
        out = tr(xin.to(device, dtype=model_dtype), ts,
                 encoder_hidden_states=cond.to(device, dtype=model_dtype), return_dict=False)[0]
        rec.phase = None
        rec.capture = False
        return out.float()

    t_loop = time.time()
    sec_per_step = []
    denoised = None
    denoised_ref_diff = None
    rec.running_on = True          # 全 step の running max (device 上で torch.maximum)
    for i in range(n_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        ts0 = time.time()
        is_first, is_last = (i == 0), (i == last_idx)
        tensors[f"traj_x_{i:03d}"] = x.float().cpu()     # 各 step の入力 x (A3 の発散 step 特定用)
        if is_first:
            tensors["x_step0"] = x.float().cpu()
        if step_probe is not None:
            step_probe.tag = (i, "cond")
        pc = dit(x, sigma, pos_cond, "step0_cond" if is_first else ("last_cond" if is_last else None),
                 is_first and capture_phase == "cond")
        if is_first and capture_phase == "cond":
            harvest_capture()
        if step_probe is not None:
            step_probe.tag = (i, "uncond")
        pu = dit(x, sigma, neg_cond, "step0_uncond" if is_first else ("last_uncond" if is_last else None),
                 is_first and capture_phase == "uncond")
        if is_first and capture_phase == "uncond":
            harvest_capture()
        if step_probe is not None:
            step_probe.tag = None      # 以降 (denoised 突合の再 forward 等) は記録しない
        pred = cfg_combine(pu, pc, args.cfg)
        denoised = denoised_from_pred(x.float(), sigma.to(device), pred)
        if is_first:
            # 手書き denoised と diffusers_anima の _predict_denoised_const の突合 (統計 hook を汚さないよう running を止める)
            rec.running_on = False
            ref_den = _predict_denoised_const(
                tr, x, sigma=sigma.to(device), pos_cond=pos_cond.to(device), neg_cond=neg_cond.to(device),
                guidance_scale=args.cfg, cfg_batch_mode="split", model_dtype=model_dtype)
            rec.running_on = True
            denoised_ref_diff = float((ref_den.float() - denoised).abs().max())
            del ref_den
            print(f"[golden] denoised_step0: 手書き vs diffusers_anima max差 = {denoised_ref_diff:.3e}")
            ctx_ref = "pos" if capture_phase == "cond" else "neg"
            ctx_equal = bool(torch.equal(tensors["dit_b0_in_ctx"], tensors[f"{ctx_ref}_adapter_out_512"]))
            if not ctx_equal:
                print(f"[golden] FAIL: block0 の cross-attn 入力が {ctx_ref} adapter 出力と不一致")
        for tag, cond_flag in (("step0", is_first), ("last", is_last)):
            if cond_flag:
                tensors[f"dit_out_{tag}_cond"] = pc.cpu()
                tensors[f"dit_out_{tag}_uncond"] = pu.cpu()
                tensors[f"dit_out_{tag}_cfg"] = pred.cpu()
                tensors[f"x_{tag}"] = x.float().cpu()
                tensors[f"sigma_{tag}"] = sigma.reshape(1).float()
                tensors[f"denoised_{tag}"] = denoised.cpu()
        x = euler_step(x.float(), denoised, sigma.to(device), sigma_next.to(device))
        if is_first:
            tensors["x_after_step0"] = x.cpu()
        sec_per_step.append(time.time() - ts0)
        print(f"[golden] step {i + 1}/{n_steps} sigma={float(sigma):.4f} {sec_per_step[-1]:.1f}s "
              f"|pred|max={float(pred.abs().max()):.3f}")
    rec.running_on = False
    if step_probe is not None:
        step_probe.tag = None
        step_probe.uninstall()
        conds = {"seed": args.seed, "dtype": getattr(args, "dtype", "fp32"), "device": args.device,
                 "prompt_id": args.prompt_id, "size": args.size, "steps": args.steps, "denoise": args.denoise,
                 "sigma_schedule": args.sigma_schedule, "cfg": args.cfg}
        off_ref, off_src = load_offline_reference()
        logit_step_report = logit_per_step_report(step_probe.records, args.logit_block, n_steps, conditions=conds,
                                                  offline=off_ref, offline_source=off_src)
        bad_calls = {f"{k[0]}/{k[1]}": v["calls"] for k, v in step_probe.records.items() if v["calls"] != 1}
        if not step_probe.records:
            print("[golden] WARN: logit-per-step が 1 回も捕捉できず (SDPA 経路でない?) → rows は空")
        elif bad_calls or len(step_probe.records) != 2 * n_steps:
            print(f"[golden] WARN: logit-per-step の記録が想定 (step x cond/uncond 各 1 回) と違う: "
                  f"records={len(step_probe.records)} (想定 {2 * n_steps}) calls!=1: {bad_calls}")
        lp = os.path.join(os.path.dirname(os.path.abspath(out_io_path)), LOGIT_STEP_FILENAME)
        with open(lp, "w", encoding="utf-8") as f:
            json.dump(logit_step_report, f, ensure_ascii=False, indent=1)
        print(f"[golden] logit-per-step: {lp}")
        print(f"[golden] logit-per-step: step0 cond vs offline = {logit_step_report['check_step0_cond_vs_offline']}")
        print(f"[golden] logit-per-step: overall_max = {logit_step_report.get('overall_max')}")
    loop_sec = time.time() - t_loop
    running_max = {k: float(v) for k, v in rec.running.items()}
    del pos_cond, neg_cond
    # DiT は以後不要: 参照 (hook 登録済みの block・tf bf16 コピー含む) を全て消して解放してから VAE decode
    tf_copies.clear()
    del tr, core, blocks, ad
    _free_memory()
    # first モード: 1 step だけなので「最終 latent」は step0 の x0 予測 (denoised) を使う
    latent_final = x if args.denoise == "full" else denoised
    tensors["latent_final"] = latent_final.float().cpu()
    tensors[f"traj_x_{n_steps:03d}"] = latent_final.float().cpu()

    # ---- 4. VAE decode (元 / conv2d 置換) ----
    z = denormalize_latents(latent_final.float(), vae.config.latents_mean, vae.config.latents_std)
    z = z.to(device=device, dtype=model_dtype)
    tensors["vae_in_z"] = z.float().cpu()
    rec.phase = "decode"
    for name, m in vae.named_modules():
        if name.startswith("decoder.") and name.endswith("time_conv"):
            rec.hook_count(m, f"time_conv:{name}")
    t_vae = time.time()
    out_orig = vae.decode(z, return_dict=False)[0]
    vae_sec = time.time() - t_vae
    rec.phase = None
    out_orig = out_orig.float()
    tensors["vae_out"] = out_orig.cpu()
    t_vae2 = time.time()
    skip_vae_check = bool(args.no_vae_check) or is_bf16   # bf16 は conv2d 置換比較の限界 1e-4 が無意味
    if skip_vae_check:
        out_c2, vae2_sec = out_orig, 0.0
    else:
        with vae_t1_conv2d_patch(vae):
            out_c2 = vae.decode(z, return_dict=False)[0].float()
        vae2_sec = time.time() - t_vae2
    d = (out_orig - out_c2).abs()
    # uint8 化後の不一致画素率 (decode_latents と同じ丸め)
    def to_u8(o):
        return (((o[:, :, 0].clamp(-1, 1) + 1.0) / 2.0).clamp(0, 1) * 255).round().to(torch.uint8)
    u8_diff = float((to_u8(out_orig) != to_u8(out_c2)).float().mean())
    time_conv_calls = {k: v for k, v in rec.call_counts.items() if k.startswith("time_conv:")}
    vae_check = {
        "max_abs_diff": float(d.max()), "mae": float(d.mean()),
        "uint8_mismatch_ratio": u8_diff,
        "time_conv_total_calls_in_t1_decode": int(sum(time_conv_calls.values())),
        "n_time_conv_modules": len(time_conv_calls),
        "decode_sec_orig": round(vae_sec, 2), "decode_sec_conv2d": round(vae2_sec, 2),
        "note": "conv2d 版 = 全 QwenImageCausalConv3d を weight[:,:,2*pad_t] の conv2d に置換。"
                "time_conv 呼出 0 = upsample3d が T=1 初回チャンクで 'Rep' 扱い (時間方向 2 倍化なし)",
    }
    print(f"[golden] VAE check: max={vae_check['max_abs_diff']:.3e} MAE={vae_check['mae']:.3e} "
          f"u8不一致={u8_diff:.2e} time_conv呼出={vae_check['time_conv_total_calls_in_t1_decode']}")

    # PNG (golden 画像)
    from PIL import Image
    img_np = to_u8(out_orig)[0].permute(1, 2, 0).cpu().numpy()
    png_path = os.path.join(args.out_dir, "anima_golden_decode.png")
    Image.fromarray(img_np).save(png_path)

    if probe is not None:
        probe.uninstall()
    rec.remove()

    # bf16 では手書き CFG (fp32) と pipeline (bf16 のまま CFG) が正当に食い違う → ゲートから外す (meta には残す)
    gates = evaluate_gates(sigma_check, vae_check, ctx_equal, None if is_bf16 else denoised_ref_diff,
                           vae_checked=not skip_vae_check,
                           ctx_gate_name=("b0_ctx_equals_pos_adapter_out" if capture_phase == "cond"
                                          else "b0_ctx_equals_neg_adapter_out"))
    for gname, gv in gates.items():
        print(f"[golden] GATE {'PASS' if gv['pass'] else 'FAIL'} {gname}: {gv['value']} (limit {gv['limit']})")

    meta = OrderedDict()
    meta["prompt"] = prompt
    meta["negative"] = negative
    meta["prompt_id"] = args.prompt_id
    meta["model"] = MODEL_KEY
    meta["seed"] = args.seed
    meta["size"] = args.size
    meta["latent_shape"] = [1, LATENT_CH, 1, lh, lw]
    meta["steps"] = args.steps
    meta["steps_run"] = n_steps
    meta["denoise_mode"] = args.denoise
    meta["sampler"] = "euler (CONST / rectified flow・split CFG)"
    meta["sigma_schedule"] = args.sigma_schedule
    meta["cfg"] = args.cfg
    meta["scheduler_shift"] = float(scheduler.config.shift)
    meta["sigmas"] = [float(s) for s in sigmas]
    meta["sigma_selfcheck_max_diff"] = sigma_check
    meta["token_counts"] = {"pos_qwen": n_qwen_pos, "pos_t5": n_t5_pos, "neg_qwen": n_qwen_neg, "neg_t5": n_t5_neg}
    meta["vae_check"] = vae_check
    meta["vae_latents_mean"] = list(vae.config.latents_mean)
    meta["vae_latents_std"] = list(vae.config.latents_std)
    meta["timing_sec"] = {"load": round(load_sec, 1), "loop": round(loop_sec, 1),
                          "per_step": [round(s, 2) for s in sec_per_step], "vae_decode": round(vae_sec, 1)}
    meta["comparability_note"] = ("steps/simple/cfg のみ E-4 に揃えた。E-4 は er_sde・seed 1000-1003・bf16 で、"
                                  "本 golden (Euler・seed 1234・fp32) とは画像を直接比較できない。")
    meta["denoised_step0_ref_diff"] = denoised_ref_diff
    meta["gates"] = gates
    meta["run_dtype"] = dtype_name
    meta["saved_dtype"] = "float32 (bf16 実行でも保存は f32 に上げる)"
    meta["capture_blocks"] = capture_blocks
    meta["tf_bf16"] = tf_bf16
    meta["bf16_ruler"] = ("full_e2e (A3 の e2e 物差し専用・A2 判定に使わない)" if is_bf16 else
                          ("teacher_forcing (dit_b{N}_tfbf16_*・A2 判定用)" if tf_bf16 else None))
    meta["extra_hooks"] = extra
    if capture_phase != "cond":      # 既定 cond では meta も従来どおり (新キーを足さない)
        meta["capture_phase"] = capture_phase
    if step_probe is not None:       # OFF では meta にも新キーを足さない (既定出力不変)
        meta["logit_per_step"] = True
        meta["logit_block"] = args.logit_block
    meta["env"] = {"device": device, "dtype": dtype_name, "torch": torch.__version__, "fp32_mode": tf32_mode,
                   "threads": torch.get_num_threads()}
    try:
        import transformers
        import diffusers
        meta["env"]["transformers"] = transformers.__version__
        meta["env"]["diffusers"] = diffusers.__version__
    except Exception:
        pass
    acts = dict(rec.stats)
    acts.update(running_to_stats(running_max))
    if extra:
        logit_running, logit_info = logit_running_to_stats(rec.logit)
        acts.update(running_to_stats(logit_running))
        meta["attn_logit"] = logit_info
        n_calls = sum(v["calls"] for v in logit_info.values())
        meta["attn_logit_total_calls"] = n_calls
        if n_calls == 0:
            print("[golden] WARN: attention logit を 1 回も捕捉できず (SDPA 経路でない?) → attn_logit は空")
    meta["activations"] = acts
    meta["fp16_summary"] = fp16_summary(acts)
    meta["fp16_summary_by_group"] = fp16_summary_grouped(acts)
    return tensors, meta


def save_outputs(args, tensors, meta, io_path):
    io_save, smeta, skipped, cropped = build_save_dict(tensors, croppable=frozenset())
    from safetensors.torch import save_file
    smeta = {**{k: str(v) for k, v in smeta.items()},
             "seed": str(args.seed), "prompt": meta["prompt"], "model": MODEL_KEY}
    save_file(io_save, io_path, metadata=smeta)
    meta["saved_keys"] = sorted(io_save.keys())
    meta["f16_skipped"] = skipped
    meta["cropped"] = [{"name": n, "full": f, "crop": c} for n, f, c in cropped]
    return io_save


def compare_common(da, db):
    """共通キーだけの bit 一致比較。戻り: (eq, diff, only, n_common)。
    片側にしかないキーは only に列挙するだけで eq には影響させない。共通キー 0 件は eq=False (空一致を許さない)。"""
    common = {k: da[k] for k in da if k in db}
    common_b = {k: db[k] for k in common}
    only = sorted(set(da) ^ set(db))
    _, diff, _ = compare_tensor_dicts(common, common_b)
    return (len(common) > 0 and not diff), diff, only, len(common)


def cmd_compare(a_path, b_path, common=False, exclude=()):
    from safetensors.torch import load_file
    da, db = load_file(a_path), load_file(b_path)
    if exclude:
        if not common:
            raise SystemExit("--exclude-regex は --common と併用すること")
        da, na = filter_excluded(da, exclude)
        db, nb = filter_excluded(db, exclude)
        print(f"[compare] 除外 {list(exclude)}: A から {na} / B から {nb} キー")
    print(f"[compare] {a_path} vs {b_path}: {len(da)} / {len(db)} tensors")
    if common:
        eq, diff, only, n = compare_common(da, db)
        print(f"[compare] --common: 共通 {n} キーで比較。片側のみ {len(only)} キー (FAIL にしない): {only[:20]}")
        print("[compare] BIT-EXACT (共通キー全一致)" if eq else f"[compare] 不一致 (共通キー): diff={diff[:20]}"
              + (" / 共通キー 0 件" if n == 0 else ""))
        return eq
    eq, diff, only = compare_tensor_dicts(da, db)
    if eq:
        print("[compare] BIT-EXACT (全 tensor 一致)")
    else:
        print(f"[compare] 不一致: diff={diff[:20]} 片側のみ={only[:20]}")
    return eq


def main():
    ap = argparse.ArgumentParser(description="Anima A0 golden ダンプ (FP32・研究機 anima venv)")
    ap.add_argument("--selftest", action="store_true", help="重み不要の純関数テスト")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="2 つの safetensors の bit 一致確認")
    ap.add_argument("--common", action="store_true",
                    help="--compare 用: 共通キーだけで bit 比較 (片側のみのキーは列挙のみ・FAIL にしない)。"
                         "既存 golden と拡張版の既定引数再ダンプの bit 一致確認用")
    ap.add_argument("--out-dir", dest="out_dir", default=None,
                    help="出力先 (研究機 models/anima/golden/・gitignore 下)")
    ap.add_argument("--device", default="cpu", help="cpu / cuda (cuda でも fp32・TF32 無効)")
    ap.add_argument("--denoise", choices=["full", "first"], default="full",
                    help="full=全 step 実行 / first=最初の 1 step のみ (軽量・最終 latent は step0 の x0 予測)")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--cfg", type=float, default=DEFAULT_CFG)
    ap.add_argument("--sigma-schedule", dest="sigma_schedule", default="simple",
                    choices=["simple", "beta", "normal", "uniform"])
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--prompt-id", dest="prompt_id", default=PROMPT_ID)
    ap.add_argument("--no-vae-check", dest="no_vae_check", action="store_true",
                    help="conv2d 置換 decode の比較を省略 (時間短縮)")
    ap.add_argument("--determinism", action="store_true", help="同一プロセスで 2 回ダンプして bit 一致を確認")
    ap.add_argument("--capture-blocks", dest="capture_blocks", default="0",
                    help="tensor 捕捉する DiT block (カンマ区切り or 'a2' = 0,15,25,27)。既定 '0' = 従来どおり。"
                         "block0 は常に含める")
    ap.add_argument("--extra-hooks", dest="extra_hooks", action="store_true",
                    help="A0' 拡張 hook (to_q/k/v・P·V・ff pre-GELU・adaLN-LoRA 中間・adapter 内・attention logit max)")
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="fp32",
                    help="fp32 (既定・従来) / bf16 (full-bf16 e2e 実行版 = A3 の e2e 物差し専用・block 間で誤差が累積する"
                         "ので A2 の判定には使わない。保存は f32・出力先は fp32 と分けること)")
    ap.add_argument("--tf-bf16", dest="tf_bf16", action="store_true",
                    help="A2 の bf16 物差し (teacher-forcing): fp32 run のまま、各 capture block 入力を bf16 に"
                         "キャストして当該 block を bf16 単独で通し dit_b{N}_tfbf16_* で保存 (--dtype fp32 のみ)")
    ap.add_argument("--logit-per-step", dest="logit_per_step", action="store_true",
                    help="A2-P P6: block25 attn1 の logit max/min/位置を step x cond/uncond ごとに記録 "
                         f"(<out-dir>/{LOGIT_STEP_FILENAME})。既定 OFF = 従来出力 bit 不変。--extra-hooks と併用不可・"
                         "既存 golden のある --out-dir は拒否")
    ap.add_argument("--capture-phase", dest="capture_phase", choices=CAPTURE_PHASES, default="cond",
                    help="block 内部捕捉・extra-hooks・tf-bf16 を step0 の cond (既定・従来) / uncond forward で行う。"
                         "キー名は同じ。別プロセス・別 --out-dir・既存 golden のある out-dir は拒否")
    ap.add_argument("--check-uncond", dest="check_uncond", nargs=2, metavar=("COND_IO", "UNCOND_IO"),
                    help="U1 ゲート (a)〜(d) を cond golden と uncond 走行の io safetensors で確認 (重み不要)")
    ap.add_argument("--exclude-regex", dest="exclude_regex", action="append", default=[],
                    help="--compare --common 用: 比較から除くキーの正規表現 (複数可・re.search)")
    ap.add_argument("--logit-block", dest="logit_block", type=int, default=25,
                    help="--logit-per-step の対象 DiT block (既定 25・オフライン値との比較は 25 のみ)")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.check_uncond:
        sys.exit(0 if cmd_check_uncond(*args.check_uncond) else 1)
    if args.compare:
        sys.exit(0 if cmd_compare(*args.compare, common=args.common, exclude=args.exclude_regex) else 1)
    if not args.out_dir:
        ap.error("--out-dir が必要 (--selftest / --compare を除く)")

    try:
        err = validate_args(args)
    except ValueError as e:
        ap.error(str(e))
    if err:
        ap.error(err)
    if args.determinism and not args.device.startswith("cuda"):
        ap.error("--determinism (同一プロセス 2 回) は CPU だと RAM ~30GB になるため禁止。"
                 "プロセスを分けて 2 回実行し --compare A B を使うこと")
    if args.logit_per_step or args.capture_phase != "cond":
        why = check_logit_out_dir(args.out_dir)
        if why:
            ap.error(why)
    os.makedirs(args.out_dir, exist_ok=True)
    io_path = os.path.join(args.out_dir, "anima_io.safetensors")
    t0 = time.time()
    tensors, meta = run_dump(args, io_path)
    io_save = save_outputs(args, tensors, meta, io_path)
    meta["io_safetensors_bytes"] = os.path.getsize(io_path)
    meta["io_sha256"] = sha256_file(io_path)

    if args.determinism:
        print("[golden] 決定性確認: 2 回目のダンプ ...")
        tensors2, _ = run_dump(args, io_path)
        io_save2, _, _, _ = build_save_dict(tensors2, croppable=frozenset())
        eq, diff, only = compare_tensor_dicts(io_save, io_save2)
        meta["determinism"] = {"mode": "same-process-2runs", "bit_exact": bool(eq),
                               "diff_keys": diff[:50], "only_one_side": only[:50]}
        print(f"[golden] 決定性: {'BIT-EXACT' if eq else 'NOT bit-exact: ' + str(diff[:10])}")

    meta["total_sec"] = round(time.time() - t0, 1)
    json_path = os.path.join(args.out_dir, "anima_golden_meta.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    fs = meta["fp16_summary"]
    failed = [k for k, v in meta["gates"].items() if not v["pass"]]
    if meta.get("determinism") and not meta["determinism"]["bit_exact"]:
        failed.append("determinism")
    print("\n" + "=" * 70)
    print(f"io     : {io_path} ({meta['io_safetensors_bytes'] / 1e6:.1f} MB) sha256={meta['io_sha256'][:16]}...")
    print(f"meta   : {json_path}")
    print(f"FP16   : {fs['verdict_hint']}")
    for r in fs["top10_max_abs"][:5]:
        print(f"   max|x| {_fmt(r['max_abs']):>10}  {r['name']}")
    print(f"VAE    : conv3d->conv2d(T=1) max={meta['vae_check']['max_abs_diff']:.3e} "
          f"MAE={meta['vae_check']['mae']:.3e}")
    for grp, gs in meta["fp16_summary_by_group"].items():
        print(f"FP16[{grp}]: {gs['verdict_hint']}")
    print("GATES  :", "ALL PASS" if not failed else f"FAIL {failed}")
    print("=" * 70)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
