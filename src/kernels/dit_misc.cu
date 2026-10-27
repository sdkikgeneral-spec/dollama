// dit_misc カーネル実装 (Anima A2-1)
#include "kernels/dit_misc.cuh"
#include "kernels/utils.cuh"

#include <cuda_fp16.h>

#include <cmath>

namespace dollama
{

static constexpr int DM_THREADS = 256;

static inline int dm_grid(long long total)
{
    long long bl = (total + DM_THREADS - 1) / DM_THREADS;
    return static_cast<int>(bl < 65535 ? bl : 65535);
}

// ----------------------------------------------------------------
// FP16 -> FP32
// ----------------------------------------------------------------
static __global__ void f16_to_f32_kernel(const __half* in, float* out, long long n)
{
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
    {
        out[i] = __half2float(in[i]);
    }
}

void launch_f16_to_f32(const __half* d_in, float* d_out, long long n)
{
    if (n <= 0)
    {
        return;
    }
    f16_to_f32_kernel<<<dm_grid(n), DM_THREADS>>>(d_in, d_out, n);
    CUDA_CHECK_KERNEL();
}

// ----------------------------------------------------------------
// embedding gather: 1 ブロック = 出力 1 行 (b, t)
// ----------------------------------------------------------------
static __global__ void embedding_gather_kernel(const __half*  table,
                                               const int64_t* ids,
                                               const float*   row_scale,
                                               __half*        out,
                                               int n_tokens,
                                               int out_len,
                                               int dim,
                                               int vocab)
{
    const long long row = blockIdx.x;                    // b*out_len + t
    const int  b   = static_cast<int>(row / out_len);
    const int  t   = static_cast<int>(row - static_cast<long long>(b) * out_len);
    __half* orow = out + row * dim;

    bool  valid = false;
    long long  id    = 0;
    float sc    = 1.0f;
    if (t < n_tokens)
    {
        const long long k = static_cast<long long>(b) * n_tokens + t;
        id = static_cast<long long>(ids[k]);
        valid = (id >= 0 && id < vocab);
        if (valid && row_scale != nullptr)
        {
            sc = row_scale[k];
        }
    }

    for (int d = threadIdx.x; d < dim; d += blockDim.x)
    {
        if (valid)
        {
            float v = __half2float(table[id * dim + d]);
            if (row_scale != nullptr)
            {
                v *= sc;
            }
            orow[d] = __float2half(v);
        }
        else
        {
            orow[d] = __float2half(0.0f);
        }
    }
}

void launch_embedding_gather_f16(const __half*  d_table,
                                 const int64_t* d_ids,
                                 const float*   d_row_scale,
                                 __half*        d_out,
                                 int            B,
                                 int            n_tokens,
                                 int            out_len,
                                 int            dim,
                                 int            vocab)
{
    if (B <= 0 || out_len <= 0 || dim <= 0)
    {
        return;
    }
    if (n_tokens < 0 || n_tokens > out_len)
    {
        throw std::invalid_argument("launch_embedding_gather_f16: n_tokens must be in [0, out_len]");
    }
    const long long rows = static_cast<long long>(B) * out_len;
    embedding_gather_kernel<<<static_cast<unsigned>(rows), DM_THREADS>>>(
        d_table, d_ids, d_row_scale, d_out, n_tokens, out_len, dim, vocab);
    CUDA_CHECK_KERNEL();
}

// ----------------------------------------------------------------
// timestep embedding FP32。grid = (ceil(half/256), B)。
// t_ptr != nullptr なら t_ptr[b]、nullptr なら t_scalar。
// ----------------------------------------------------------------
static __global__ void timestep_embedding_f32_kernel(float*       out,
                                                     const float* t_ptr,
                                                     float        t_scalar,
                                                     int          dim,
                                                     int          half,
                                                     double       log_max_period)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i >= half)
    {
        return;
    }
    // meson 既定の fast_math (--use_fast_math) では expf/sinf/cosf が近似化されるため、
    // 周波数・角度は double で計算し最後に float へ丸める (double 版は fast_math の影響を受けない)。
    const double t = static_cast<double>((t_ptr != nullptr) ? t_ptr[b] : t_scalar);
    const double exponent = -log_max_period * static_cast<double>(i) / static_cast<double>(half);
    const double freq     = exp(exponent);
    const double arg      = t * freq;
    float* o = out + static_cast<long long>(b) * dim;
    o[i]        = static_cast<float>(cos(arg));
    o[half + i] = static_cast<float>(sin(arg));
}

static void run_timestep_f32(float* d_out, const float* d_t, float t, int B, int dim, float max_period)
{
    if (dim <= 0 || B <= 0)
    {
        return;
    }
    if (dim % 2 != 0)
    {
        throw std::invalid_argument("launch_timestep_embedding_f32: dim must be even");
    }
    const int half = dim / 2;
    dim3 grid(static_cast<unsigned>(ceil_div(half, DM_THREADS)), static_cast<unsigned>(B));
    timestep_embedding_f32_kernel<<<grid, DM_THREADS>>>(d_out, d_t, t, dim, half, std::log(static_cast<double>(max_period)));
    CUDA_CHECK_KERNEL();
}

void launch_timestep_embedding_f32(float* d_out, float timestep, int dim, float max_period)
{
    run_timestep_f32(d_out, nullptr, timestep, 1, dim, max_period);
}

void launch_timestep_embedding_f32_batched(float*       d_out,
                                           const float* d_timesteps,
                                           int          B,
                                           int          dim,
                                           float        max_period)
{
    run_timestep_f32(d_out, d_timesteps, 0.0f, B, dim, max_period);
}

// ----------------------------------------------------------------
// split / merge heads (unet.cu:198-242 の複製 + B 軸)。純コピー。
// ----------------------------------------------------------------
static __global__ void split_heads_b_kernel(const __half* in, __half* out, int B, int tokens, int heads, int Dh)
{
    const long long total = static_cast<long long>(B) * tokens * heads * Dh;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<long long>(gridDim.x) * blockDim.x)
    {
        const int  d  = static_cast<int>(idx % Dh);
        long long       t1 = idx / Dh;
        const int  h  = static_cast<int>(t1 % heads);
        long long       t2 = t1 / heads;
        const int  t  = static_cast<int>(t2 % tokens);
        const int  b  = static_cast<int>(t2 / tokens);
        // in は [B, tokens, heads*Dh]、out は [B, heads, tokens, Dh]
        out[((static_cast<long long>(b) * heads + h) * tokens + t) * Dh + d] =
            in[(static_cast<long long>(b) * tokens + t) * heads * Dh + h * Dh + d];
    }
}

static __global__ void merge_heads_b_kernel(const __half* in, __half* out, int B, int tokens, int heads, int Dh)
{
    const long long total = static_cast<long long>(B) * tokens * heads * Dh;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<long long>(gridDim.x) * blockDim.x)
    {
        const int  d  = static_cast<int>(idx % Dh);
        long long       t1 = idx / Dh;
        const int  h  = static_cast<int>(t1 % heads);
        long long       t2 = t1 / heads;
        const int  t  = static_cast<int>(t2 % tokens);
        const int  b  = static_cast<int>(t2 / tokens);
        // in は [B, heads, tokens, Dh]、out は [B, tokens, heads*Dh]
        out[(static_cast<long long>(b) * tokens + t) * heads * Dh + h * Dh + d] =
            in[((static_cast<long long>(b) * heads + h) * tokens + t) * Dh + d];
    }
}

void launch_split_heads_b(const __half* d_in, __half* d_out, int B, int tokens, int heads, int Dh)
{
    const long long total = static_cast<long long>(B) * tokens * heads * Dh;
    if (total <= 0)
    {
        return;
    }
    split_heads_b_kernel<<<dm_grid(total), DM_THREADS>>>(d_in, d_out, B, tokens, heads, Dh);
    CUDA_CHECK_KERNEL();
}

void launch_merge_heads_b(const __half* d_in, __half* d_out, int B, int tokens, int heads, int Dh)
{
    const long long total = static_cast<long long>(B) * tokens * heads * Dh;
    if (total <= 0)
    {
        return;
    }
    merge_heads_b_kernel<<<dm_grid(total), DM_THREADS>>>(d_in, d_out, B, tokens, heads, Dh);
    CUDA_CHECK_KERNEL();
}

} // namespace dollama
