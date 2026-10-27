// gated_residual_add カーネル実装 (Anima A2-1)
// 設計: grid-stride の要素ごとカーネル。c が最速軸 (coalesced)。
#include "kernels/gated_residual_add.cuh"
#include "kernels/dit_reduce.cuh"
#include "kernels/utils.cuh"

#include <cuda_fp16.h>
#include <stdexcept>

namespace dollama
{

static constexpr int GRA_THREADS = 256;

template <typename TY>
static __global__ void gated_residual_add_kernel(float* __restrict__ x,
                                                 const float* __restrict__ gate,
                                                 const TY* __restrict__ y,
                                                 long long total,
                                                 int  T,
                                                 int  C,
                                                 int  ld)
{
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<long long>(gridDim.x) * blockDim.x)
    {
        const long long row = idx / C;
        const int  c   = static_cast<int>(idx - row * C);
        const int  b   = static_cast<int>(row / T);
        x[idx] = fmaf(gate[static_cast<long long>(b) * ld + c], dit_to_f(y[idx]), x[idx]);
    }
}

template <typename TY>
static void launch_gra(float* d_x, const float* d_gate, const TY* d_y, int B, int T, int C, int ld)
{
    if (ld < C && B > 0 && T > 0 && C > 0)
    {
        throw std::invalid_argument("launch_gated_residual_add_ld: ld < C");
    }
    if (B <= 0 || T <= 0 || C <= 0)
    {
        return;
    }
    const long long total = static_cast<long long>(B) * T * C;
    long long bl = (total + GRA_THREADS - 1) / GRA_THREADS;
    const int blocks = static_cast<int>(bl < 65535 ? bl : 65535);
    gated_residual_add_kernel<TY><<<blocks, GRA_THREADS>>>(d_x, d_gate, d_y, total, T, C, ld);
    CUDA_CHECK_KERNEL();
}

void launch_gated_residual_add_f16_ld(float*        d_x,
                                      const float*  d_gate,
                                      const __half* d_y,
                                      int           B,
                                      int           T,
                                      int           C,
                                      int           ld)
{
    launch_gra<__half>(d_x, d_gate, d_y, B, T, C, ld);
}

void launch_gated_residual_add_f32_ld(float*       d_x,
                                      const float* d_gate,
                                      const float* d_y,
                                      int          B,
                                      int          T,
                                      int          C,
                                      int          ld)
{
    launch_gra<float>(d_x, d_gate, d_y, B, T, C, ld);
}

// 旧口: ld = C のラッパ
void launch_gated_residual_add_f16(float*        d_x,
                                   const float*  d_gate,
                                   const __half* d_y,
                                   int           B,
                                   int           T,
                                   int           C)
{
    launch_gra<__half>(d_x, d_gate, d_y, B, T, C, C);
}

void launch_gated_residual_add_f32(float*       d_x,
                                   const float* d_gate,
                                   const float* d_y,
                                   int          B,
                                   int          T,
                                   int          C)
{
    launch_gra<float>(d_x, d_gate, d_y, B, T, C, C);
}

} // namespace dollama
