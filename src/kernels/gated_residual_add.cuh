// gated_residual_add — ホストラッパー宣言 (Anima A2-1 / DiT 残差更新)
// 対象: RTX5080 (Blackwell / sm_120) / CUDA Runtime API のみ
#pragma once

#include <cuda_fp16.h>

namespace dollama
{

// ----------------------------------------------------------------
// gated_residual_add: x[b*T+t, c] += gate[b, c] * y[b*T+t, c]
//
//   x    : [B*T, C] FP32 (in/out・残差ストリーム)
//   gate : [B, C]   FP32
//   y    : [B*T, C] FP16 (_f16 口) または FP32 (_f32 口)
//
// 加算は FP32 (fmaf)。x と y は別バッファであること (x==y は不可)。
// ----------------------------------------------------------------
void launch_gated_residual_add_f16(float*        d_x,
                                   const float*  d_gate,
                                   const __half* d_y,
                                   int           B,
                                   int           T,
                                   int           C);

void launch_gated_residual_add_f32(float*       d_x,
                                   const float* d_gate,
                                   const float* d_y,
                                   int          B,
                                   int          T,
                                   int          C);

// stride 付き口: gate を b*ld で読む ([B,3C] chunk 配置では gate = base + 2C, ld = 3C)。
// 旧口は ld = C のラッパ (出力 bit 不変)。ld >= C。
void launch_gated_residual_add_f16_ld(float*        d_x,
                                      const float*  d_gate,
                                      const __half* d_y,
                                      int           B,
                                      int           T,
                                      int           C,
                                      int           ld);

void launch_gated_residual_add_f32_ld(float*       d_x,
                                      const float* d_gate,
                                      const float* d_y,
                                      int          B,
                                      int          T,
                                      int          C,
                                      int          ld);

} // namespace dollama
