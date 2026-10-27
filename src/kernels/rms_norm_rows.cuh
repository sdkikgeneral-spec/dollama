// rms_norm_rows — ホストラッパー宣言 (Anima A2-1 / DiT・adapter の RMSNorm)
// 対象: RTX5080 (Blackwell / sm_120) / CUDA Runtime API のみ
#pragma once

#include <cuda_fp16.h>

namespace dollama
{

// ----------------------------------------------------------------
// rms_norm_rows: 各行 (幅 C) を RMSNorm する。
//
//   inv = (sum(x^2) > 0) ? rsqrt(sum(x^2)/C + eps) : 0
//   out[r, c] = x[r, c] * inv * w[c]        (w == nullptr なら w = 1)
//
//   * 全零行は 0 を返す (eps=0 でも NaN にならない。cross-attn の zero pad 行対策)。
//   * 二乗和は FP32 蓄積。出力が FP16 の口は最後に __float2half。
//   * in-place 可 (out == in)。
//   * C は任意。C <= 256 は 1 warp = 1 行 (qk-norm 幅 64/128 向け・行数が非常に多い)、
//     それ以外は 1 block = 1 行 (幅 1024/2048 向け)。
//   * 行はメモリ上で連続 (行間 stride = C) であること。
//     [tokens, heads*Dh] を「幅 Dh の rows = tokens*heads 行」として渡せば head 単位 qk-norm になる。
//
// 口の違い:
//   _f16          : FP16 in / FP16 weight / FP16 out
//   _f16_wf32     : FP16 in / FP32 weight / FP16 out
//   _f32          : FP32 in / FP32 weight / FP32 out (embedded_timestep 用・幅 2048)
// ----------------------------------------------------------------
void launch_rms_norm_rows_f16(const __half* d_in,
                              const __half* d_weight,  // nullptr 可
                              __half*       d_out,
                              long long          rows,
                              int           C,
                              float         eps);

void launch_rms_norm_rows_f16_wf32(const __half* d_in,
                                   const float*  d_weight,  // nullptr 可
                                   __half*       d_out,
                                   long long          rows,
                                   int           C,
                                   float         eps);

void launch_rms_norm_rows_f32(const float* d_in,
                              const float* d_weight,  // nullptr 可
                              float*       d_out,
                              long long         rows,
                              int          C,
                              float        eps);

} // namespace dollama
