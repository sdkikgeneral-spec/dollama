// rms_norm_rows カーネル実装 (Anima A2-1)
// 設計:
//   - C <= 256: 1 warp = 1 行 (ブロックあたり 8 行)。レーンが c = lane, lane+32, ... を担当。
//   - C  > 256: 1 block (256 スレッド) = 1 行。
//   - 各スレッドは自分が読んだ要素だけを書くので in-place 安全。
//   - 全零行は inv=0 で 0 を返す (eps=0 でも NaN を出さない)。
#include "kernels/rms_norm_rows.cuh"
#include "kernels/dit_reduce.cuh"
#include "kernels/utils.cuh"

#include <cuda_fp16.h>

namespace dollama
{

static constexpr int RMS_WARP_ROWS_PER_BLOCK = 8;   // warp 版: 256 スレッド = 8 warp
static constexpr int RMS_BLOCK_THREADS       = 256;
static constexpr int RMS_WARP_MAX_C          = 256;

// 重み読み出し: w==nullptr なら 1。
template <typename TW>
__device__ __forceinline__ float rms_w(const TW* w, int c)
{
    return (w == nullptr) ? 1.0f : dit_to_f(w[c]);
}

template <typename TI, typename TW, typename TO>
static __global__ void rms_norm_warp_kernel(const TI* in,
                                            const TW* __restrict__ w,
                                            TO*       out,
                                            long long rows,
                                            int  C,
                                            float eps)
{
    const long long row  = static_cast<long long>(blockIdx.x) * RMS_WARP_ROWS_PER_BLOCK + (threadIdx.x >> 5);
    const int  lane = threadIdx.x & 31;
    if (row >= rows) // warp 単位で一様に抜ける (shuffle の全レーン参加を保つ)
    {
        return;
    }
    const TI* xr = in + row * C;
    TO*       orow = out + row * C;

    float ss = 0.0f;
    for (int c = lane; c < C; c += 32)
    {
        const float v = dit_to_f(xr[c]);
        ss += v * v;
    }
    ss = dit_warp_sum(ss);
    const float inv = (ss > 0.0f) ? rsqrtf(ss / static_cast<float>(C) + eps) : 0.0f;

    for (int c = lane; c < C; c += 32)
    {
        dit_from_f(dit_to_f(xr[c]) * inv * rms_w(w, c), orow[c]);
    }
}

template <typename TI, typename TW, typename TO>
static __global__ void rms_norm_block_kernel(const TI* in,
                                             const TW* __restrict__ w,
                                             TO*       out,
                                             int   C,
                                             float eps)
{
    __shared__ float s_red[32];
    const long long row = blockIdx.x;
    const TI* xr   = in + row * C;
    TO*       orow = out + row * C;

    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x)
    {
        const float v = dit_to_f(xr[c]);
        ss += v * v;
    }
    ss = dit_block_sum(ss, s_red);
    const float inv = (ss > 0.0f) ? rsqrtf(ss / static_cast<float>(C) + eps) : 0.0f;

    for (int c = threadIdx.x; c < C; c += blockDim.x)
    {
        dit_from_f(dit_to_f(xr[c]) * inv * rms_w(w, c), orow[c]);
    }
}

template <typename TI, typename TW, typename TO>
static void launch_rms(const TI* d_in, const TW* d_w, TO* d_out, long long rows, int C, float eps)
{
    if (rows <= 0 || C <= 0)
    {
        return;
    }
    if (C <= RMS_WARP_MAX_C)
    {
        const long long blocks = (rows + RMS_WARP_ROWS_PER_BLOCK - 1) / RMS_WARP_ROWS_PER_BLOCK;
        rms_norm_warp_kernel<TI, TW, TO><<<static_cast<unsigned>(blocks),
                                           RMS_WARP_ROWS_PER_BLOCK * 32>>>(
            d_in, d_w, d_out, rows, C, eps);
    }
    else
    {
        rms_norm_block_kernel<TI, TW, TO><<<static_cast<unsigned>(rows), RMS_BLOCK_THREADS>>>(
            d_in, d_w, d_out, C, eps);
    }
    CUDA_CHECK_KERNEL();
}

void launch_rms_norm_rows_f16(const __half* d_in,
                              const __half* d_weight,
                              __half*       d_out,
                              long long          rows,
                              int           C,
                              float         eps)
{
    launch_rms<__half, __half, __half>(d_in, d_weight, d_out, rows, C, eps);
}

void launch_rms_norm_rows_f16_wf32(const __half* d_in,
                                   const float*  d_weight,
                                   __half*       d_out,
                                   long long          rows,
                                   int           C,
                                   float         eps)
{
    launch_rms<__half, float, __half>(d_in, d_weight, d_out, rows, C, eps);
}

void launch_rms_norm_rows_f32(const float* d_in,
                              const float* d_weight,
                              float*       d_out,
                              long long         rows,
                              int          C,
                              float        eps)
{
    launch_rms<float, float, float>(d_in, d_weight, d_out, rows, C, eps);
}

} // namespace dollama
