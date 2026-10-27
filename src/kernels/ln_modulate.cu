// ln_modulate カーネル実装 (Anima A2-1 / DiT AdaLN)
// 設計: 1 ブロック = 1 行。行を shared に載せ、mean → var (2 パス) → 出力の 3 段。
#include "kernels/ln_modulate.cuh"
#include "kernels/dit_reduce.cuh"
#include "kernels/utils.cuh"

#include <cuda_fp16.h>

namespace dollama
{

static constexpr int LNM_THREADS = 256;
static constexpr int LNM_MAX_C   = 12256; // 動的 C*4 + 静的 s_red[32] 128B <= 48KB 既定上限

static __global__ void ln_modulate_kernel(const float* __restrict__ x,
                                          const float* __restrict__ shift,
                                          const float* __restrict__ scale,
                                          __half*      __restrict__ out,
                                          int   T,
                                          int   C,
                                          int   ld,
                                          float eps)
{
    extern __shared__ float s_row[]; // [C]
    __shared__ float s_red[32];

    const long long row = blockIdx.x;
    const int  b   = static_cast<int>(row / T);
    const float* xr = x + row * C;

    // パス 1: 平均
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x)
    {
        const float v = xr[c];
        s_row[c] = v;
        sum += v;
    }
    const float mean = dit_block_sum(sum, s_red) / static_cast<float>(C);

    // パス 2: 分散 (平均からの偏差の 2 乗和)。s_row は自スレッドが書いた要素のみ読む。
    float sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x)
    {
        const float d = s_row[c] - mean;
        sq += d * d;
    }
    const float var     = dit_block_sum(sq, s_red) / static_cast<float>(C);
    const float inv_std = rsqrtf(var + eps);

    // パス 3: 正規化 + 変調 + FP16 化
    const float* sh = shift + static_cast<long long>(b) * ld;
    const float* sc = scale + static_cast<long long>(b) * ld;
    __half* orow = out + row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x)
    {
        const float xhat = (s_row[c] - mean) * inv_std;
        orow[c] = __float2half(xhat * (1.0f + sc[c]) + sh[c]);
    }
}

void launch_ln_modulate_ld(const float* d_x,
                           const float* d_shift,
                           const float* d_scale,
                           __half*      d_out,
                           int          B,
                           int          T,
                           int          C,
                           int          ld,
                           float        eps)
{
    if (B <= 0 || T <= 0 || C <= 0)
    {
        return;
    }
    if (C > LNM_MAX_C)
    {
        throw std::invalid_argument("launch_ln_modulate_ld: C too large");
    }
    if (ld < C)
    {
        throw std::invalid_argument("launch_ln_modulate_ld: ld < C");
    }
    const long long rows = static_cast<long long>(B) * T;
    ln_modulate_kernel<<<static_cast<unsigned>(rows), LNM_THREADS,
                         static_cast<size_t>(C) * sizeof(float)>>>(
        d_x, d_shift, d_scale, d_out, T, C, ld, eps);
    CUDA_CHECK_KERNEL();
}

// 旧口: ld = C のラッパ (出力は旧実装と bit 不変)
void launch_ln_modulate(const float* d_x,
                        const float* d_shift,
                        const float* d_scale,
                        __half*      d_out,
                        int          B,
                        int          T,
                        int          C,
                        float        eps)
{
    launch_ln_modulate_ld(d_x, d_shift, d_scale, d_out, B, T, C, C, eps);
}

} // namespace dollama
