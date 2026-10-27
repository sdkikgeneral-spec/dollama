// DiT 部品カーネル共通のリダクション・型変換ヘルパー (Anima A2-1)
// 対象: RTX5080 (Blackwell / sm_120) / CUDA Runtime API のみ
//
// すべて __forceinline__ (= inline) なのでヘッダに置いても複数 TU で LNK2005 にならない。
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace dollama
{

// warp 内 sum (全レーンが合計を得る)。
__device__ __forceinline__ float dit_warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

// block 内 sum (全スレッドが合計を得る)。s_red は 32 float の shared。
// 前頭の __syncthreads で s_red の連続再利用 (2 パス分散など) を安全にする。
// 前提: blockDim.x は 32 の倍数。
__device__ __forceinline__ float dit_block_sum(float v, float* s_red)
{
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;
    v = dit_warp_sum(v);
    __syncthreads();
    if (lane == 0)
    {
        s_red[wid] = v;
    }
    __syncthreads();
    float r = (lane < nw) ? s_red[lane] : 0.0f;
    return dit_warp_sum(r);
}

// 型ごとの float 変換 (テンプレートカーネル用)。
__device__ __forceinline__ float dit_to_f(float v)
{
    return v;
}
__device__ __forceinline__ float dit_to_f(__half v)
{
    return __half2float(v);
}
__device__ __forceinline__ void dit_from_f(float f, float& o)
{
    o = f;
}
__device__ __forceinline__ void dit_from_f(float f, __half& o)
{
    o = __float2half(f);
}

} // namespace dollama
