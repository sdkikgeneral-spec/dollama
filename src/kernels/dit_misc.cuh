// dit_misc — DiT 周辺の小物カーネル群 (Anima A2-1)
// 対象: RTX5080 (Blackwell / sm_120) / CUDA Runtime API のみ
//
// 収録:
//   - FP16 -> FP32 変換 (patch_embed 出力 -> 残差ストリーム初期化)
//   - embedding gather (FP16 表・int64 ids・行スケール・zero pad)
//   - timestep embedding の FP32 出力版 (既存 launch_timestep_embedding は不変)
//   - split / merge heads (unet.cu の static を複製・B 軸を追加。unet.cu / utils.cuh は不変)
//
// plain add (FP16) は既存 launch_add (elementwise.cuh・FP32 蓄積・in-place 可) をそのまま使う。
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace dollama
{

// ----------------------------------------------------------------
// FP16 -> FP32 (n 要素)。厳密 (丸めなし)。
// ----------------------------------------------------------------
void launch_f16_to_f32(const __half* d_in, float* d_out, long long n);

// ----------------------------------------------------------------
// embedding gather (FP16 表)。
//   table     : [vocab, dim] FP16
//   ids       : [B, n_tokens] int64
//   row_scale : [B, n_tokens] FP32 (nullptr 可。T5 weights 乗算。FP32 で乗じて FP16 丸め)
//   out       : [B, out_len, dim] FP16
//   out[b, t] = table[ids[b,t]] * row_scale[b,t]   (t <  n_tokens)
//   out[b, t] = 0                                   (n_tokens <= t < out_len = zero pad)
//   範囲外 id (< 0 または >= vocab) の行も 0 (OOB 読みを避ける)。
//   out_len >= n_tokens が必要。
// ----------------------------------------------------------------
void launch_embedding_gather_f16(const __half*  d_table,
                                 const int64_t* d_ids,
                                 const float*   d_row_scale,
                                 __half*        d_out,
                                 int            B,
                                 int            n_tokens,
                                 int            out_len,
                                 int            dim,
                                 int            vocab);

// ----------------------------------------------------------------
// timestep embedding の FP32 出力版 (diffusers get_timestep_embedding と同規約:
// flip_sin_to_cos=True, downscale_freq_shift=0 -> 分母 half・cos が先頭 half・sin が後半 half)。
//   freqs[i] = exp(-ln(max_period) * i / half),  arg = t * freqs[i]
//   out[b, i] = cos(arg), out[b, half+i] = sin(arg)      (half = dim/2, dim は偶数)
// 周波数・角度・三角関数は double で計算し float に丸める (既定 fast_math の近似化を受けない)。
// 小さい sigma (~0.1) では sin 成分が FP16 サブノーマル域に入るため FP32 で出す。
//
//   scalar 版 : 出力 [dim]。timestep はカーネル引数に値渡し。
//   batched 版: d_timesteps は device 上の [B] FP32、出力 [B, dim]。
// ----------------------------------------------------------------
void launch_timestep_embedding_f32(float* d_out,
                                   float  timestep,
                                   int    dim,
                                   float  max_period = 10000.0f);

void launch_timestep_embedding_f32_batched(float*       d_out,
                                           const float* d_timesteps,
                                           int          B,
                                           int          dim,
                                           float        max_period = 10000.0f);

// ----------------------------------------------------------------
// split / merge heads (B 軸付き)。
//   split: in [B, tokens, heads*Dh] -> out [B, heads, tokens, Dh]
//   merge: in [B, heads, tokens, Dh] -> out [B, tokens, heads*Dh]
// B=1 は unet.cu の launch_split_heads / launch_merge_heads と bit 一致 (純コピー)。
// in-place 不可。
// ----------------------------------------------------------------
void launch_split_heads_b(const __half* d_in, __half* d_out, int B, int tokens, int heads, int Dh);
void launch_merge_heads_b(const __half* d_in, __half* d_out, int B, int tokens, int heads, int Dh);

} // namespace dollama
