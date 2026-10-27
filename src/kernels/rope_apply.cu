// rope_apply カーネル実装 (Anima A2-1)
// 設計: 1 スレッド = 1 ペア (d, d+half_dist)。in-place 安全 (ペアの 2 要素を同一スレッドが読み書き)。
#include "kernels/rope_apply.cuh"
#include "kernels/utils.cuh"

#include <cuda_fp16.h>

namespace dollama
{

static constexpr int ROPE_THREADS = 256;

static __global__ void rope_apply_kernel(__half* __restrict__ x,
                                         const float* __restrict__ cs,
                                         const float* __restrict__ sn,
                                         long long total_pairs,
                                         int  S,
                                         int  Dh,
                                         int  half_dist)
{
    const int pairs_per_row = Dh / 2;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total_pairs;
         idx += static_cast<long long>(gridDim.x) * blockDim.x)
    {
        const long long row = idx / pairs_per_row;           // = (b*H + h)*S + s
        const int  p   = static_cast<int>(idx - row * pairs_per_row);
        const int  g   = p / half_dist;                 // 群番号
        const int  r   = p - g * half_dist;
        const int  d   = g * 2 * half_dist + r;
        const int  s   = static_cast<int>(row % S);

        __half* xr = x + row * Dh;
        const float a = __half2float(xr[d]);
        const float b = __half2float(xr[d + half_dist]);

        const long long t = static_cast<long long>(s) * Dh + d;
        const float c0 = cs[t];
        const float s0 = sn[t];
        const float c1 = cs[t + half_dist];
        const float s1 = sn[t + half_dist];

        xr[d]             = __float2half(a * c0 - b * s0);
        xr[d + half_dist] = __float2half(b * c1 + a * s1);
    }
}

void launch_rope_apply_f16(__half*      d_x,
                           const float* d_cos,
                           const float* d_sin,
                           int          B,
                           int          H,
                           int          S,
                           int          Dh,
                           int          half_dist)
{
    if (B <= 0 || H <= 0 || S <= 0 || Dh <= 0)
    {
        return;
    }
    if (half_dist <= 0 || Dh % (2 * half_dist) != 0)
    {
        throw std::invalid_argument("launch_rope_apply_f16: Dh must be a multiple of 2*half_dist");
    }
    const long long total_pairs = static_cast<long long>(B) * H * S * (Dh / 2);
    long long bl = (total_pairs + ROPE_THREADS - 1) / ROPE_THREADS;
    const int blocks = static_cast<int>(bl < 65535 ? bl : 65535);
    rope_apply_kernel<<<blocks, ROPE_THREADS>>>(d_x, d_cos, d_sin, total_pairs, S, Dh, half_dist);
    CUDA_CHECK_KERNEL();
}

} // namespace dollama
