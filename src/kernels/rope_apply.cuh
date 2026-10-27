// rope_apply — ホストラッパー宣言 (Anima A2-1 / DiT・adapter の RoPE)
// 対象: RTX5080 (Blackwell / sm_120) / CUDA Runtime API のみ
#pragma once

#include <cuda_fp16.h>

namespace dollama
{

// ----------------------------------------------------------------
// rope_apply: FP16 [B, H, S, Dh] に rotate_half 方式の RoPE を in-place 適用する。
//
//   cos_tab, sin_tab : FP32 [S, Dh] (ホスト前計算。diffusers と同じく前半・後半が複製された全幅表)
//   half_dist        : ペア距離 (通常 Dh/2。DiT Dh=128 → 64、adapter Dh=64 → 32)
//
//   Dh を 2*half_dist 幅の群に分け、群内で d (< half_dist) と d+half_dist をペアにする:
//     out[d]           = x[d]           * cos[s,d]           - x[d+half_dist] * sin[s,d]
//     out[d+half_dist] = x[d+half_dist] * cos[s,d+half_dist] + x[d]           * sin[s,d+half_dist]
//   (= x*cos + rotate_half(x)*sin, rotate_half(x) = cat(-x2, x1))
//
//   Dh % (2*half_dist) == 0 が必要 (満たさなければ例外)。
//   内部は FP32。出力のみ FP16 丸め。表は全 B・H で共有 (位置 s のみで決まる)。
//   cross-attn の q/k のように S が異なる場合は呼び出しを分け、それぞれの表を渡す。
// ----------------------------------------------------------------
void launch_rope_apply_f16(__half*      d_x,
                           const float* d_cos,
                           const float* d_sin,
                           int          B,
                           int          H,
                           int          S,
                           int          Dh,
                           int          half_dist);

} // namespace dollama
