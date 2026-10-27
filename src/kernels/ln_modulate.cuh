// ln_modulate — ホストラッパー宣言 (Anima A2-1 / DiT AdaLN)
// 対象: RTX5080 (Blackwell / sm_120) / CUDA Runtime API のみ
#pragma once

#include <cuda_fp16.h>

namespace dollama
{

// ----------------------------------------------------------------
// ln_modulate: LayerNorm (affine なし) + AdaLN 変調 → FP16
//
//   x      : [B*T, C] FP32 (残差ストリーム。row = b*T + t)
//   shift  : [B, C]   FP32
//   scale  : [B, C]   FP32
//   out    : [B*T, C] FP16
//
//   mean = sum(x)/C,  var = sum((x-mean)^2)/C   ← 2 パス
//     (外れ値 2.7e5 で 1 パス E[x^2]-E[x]^2 は桁落ちするため。既存 layernorm.cu は 1 パス)
//   xhat = (x-mean) / sqrt(var + eps)
//   out  = half( xhat * (1 + scale[b,c]) + shift[b,c] )
//
// 1 ブロック = 1 行 (256 スレッド)。行は shared memory に保持するので C <= 12256 (静的 s_red 128B 分を差し引いた 48KB 上限)。
// 内部はすべて FP32。出力の FP16 化のみ丸め (オーバーフロー時は inf: 呼び出し側の責任)。
// in-place 不可 (型が違う)。
// ----------------------------------------------------------------
void launch_ln_modulate(const float* d_x,
                        const float* d_shift,
                        const float* d_scale,
                        __half*      d_out,
                        int          B,
                        int          T,
                        int          C,
                        float        eps = 1e-6f);

// stride 付き口: shift/scale を b*ld で読む ([B,3C] chunk 配置などで
//   shift = base, scale = base + C, ld = 3C のように渡す)。ld >= C。
// 旧口 launch_ln_modulate は ld = C のラッパ (出力 bit 不変)。
void launch_ln_modulate_ld(const float* d_x,
                           const float* d_shift,
                           const float* d_scale,
                           __half*      d_out,
                           int          B,
                           int          T,
                           int          C,
                           int          ld,
                           float        eps = 1e-6f);

} // namespace dollama
