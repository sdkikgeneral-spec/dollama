// DiT 部品カーネル (Anima A2-1) の単体テスト共通ヘルパー。
// HAVE_CUDA 定義下の .cu テストからのみ include する。すべて inline / template。
//
// 方針:
//   - 入力は FP32 乱数 → (FP16 入力なら) FP16 丸め → そのデコード値を CPU 参照にも使う (カーネル誤差だけを測る)。
//   - CPU 参照は double。
//   - 閾値は相対誤差 / FP16 ulp (絶対 1e-3 は出力レンジが 480 に及ぶ ln_modulate では不成立)。
//   - massive activation パターン = 少数チャネルが 2.7e5、他は ~100 (FP32 残差ストリーム)。
//     FP16 入力のカーネルでは 2.7e5 は表現できないので FP16 上限内 (<= 6e4) に縮めて使う。
#pragma once

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "kernels/utils.cuh"

namespace dollama
{
namespace dtu
{

// ---- device 転送 ----
template <typename T>
inline T* upload(const std::vector<T>& h)
{
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
inline T* alloc_dev(size_t n)
{
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(T)));
    return d;
}

template <typename T>
inline std::vector<T> download(const T* d, size_t n)
{
    std::vector<T> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

inline void free_dev(void* p)
{
    CUDA_CHECK(cudaFree(p));
}

// ---- FP16 変換 ----
inline std::vector<__half> encode_half(const std::vector<float>& v)
{
    std::vector<__half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i)
    {
        h[i] = __float2half(v[i]);
    }
    return h;
}

inline std::vector<float> decode_half(const std::vector<__half>& h)
{
    std::vector<float> v(h.size());
    for (size_t i = 0; i < h.size(); ++i)
    {
        v[i] = __half2float(h[i]);
    }
    return v;
}

// FP16 のビット列 (bit 一致検査用)。
inline uint16_t half_bits(__half h)
{
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

// FP16 の |x| 付近の ulp (正規数: 2^(e-10)、サブノーマル域: 2^-24)。
inline float half_ulp(float x)
{
    const float a = std::fabs(x);
    if (a < 6.103515625e-5f)
    {
        return 5.9604645e-8f;
    }
    int e = 0;
    std::frexp(a, &e); // a = m * 2^e, m in [0.5, 1) → 先頭ビットの指数は e-1
    return std::ldexp(1.0f, e - 11);
}

// ---- 乱数 ----
inline std::vector<float> randn(size_t n, unsigned seed, float sigma, float mean = 0.0f)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(mean, sigma);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i)
    {
        v[i] = dist(rng);
    }
    return v;
}

// massive activation パターン: [rows, C] の各行で、固定の 2 チャネルだけ ±big (行ごとに ±2% 揺らす)、
// 他は N(0, sigma)。実モデルの残差ストリーム (block12-21 で最大 2.7e5・他は ~100) を模す。
inline std::vector<float> make_massive(int rows, int C, float big, float sigma, unsigned seed)
{
    std::vector<float> x = randn(static_cast<size_t>(rows) * C, seed, sigma);
    std::mt19937 rng(seed ^ 0x9e3779b9u);
    std::uniform_real_distribution<float> jit(0.98f, 1.02f);
    const int ch0 = C / 3;
    const int ch1 = (C > 5) ? C - 5 : 0;
    for (int r = 0; r < rows; ++r)
    {
        x[static_cast<size_t>(r) * C + ch0] = big * jit(rng);
        x[static_cast<size_t>(r) * C + ch1] = -big * jit(rng);
    }
    return x;
}

// ---- 比較 ----
// FP16 出力 (デコード済み) vs double 参照。
//   許容 = ulp_n * half_ulp(max(|got|,|ref|)) + mag_tol * mag[i] + abs_tol
//   mag が空なら mag_tol の項は 0。got が非有限なら即 FAIL。
inline bool check_half_out(const char*                name,
                           const std::vector<float>&  got,
                           const std::vector<double>& ref,
                           const std::vector<double>& mag,
                           float                      ulp_n,
                           double                     mag_tol,
                           double                     abs_tol = 0.0)
{
    double max_ratio = 0.0;
    double max_abs   = 0.0;
    size_t worst     = 0;
    for (size_t i = 0; i < got.size(); ++i)
    {
        if (!std::isfinite(got[i]))
        {
            std::cerr << "[" << name << "] non-finite output at " << i << ": " << got[i]
                      << " ref " << ref[i] << "\n";
            return false;
        }
        const double diff = std::fabs(static_cast<double>(got[i]) - ref[i]);
        const float  mx   = std::max(std::fabs(got[i]), static_cast<float>(std::fabs(ref[i])));
        double allow = static_cast<double>(ulp_n) * half_ulp(mx) + abs_tol;
        if (!mag.empty())
        {
            allow += mag_tol * mag[i];
        }
        max_abs = std::max(max_abs, diff);
        const double ratio = diff / allow;
        if (ratio > max_ratio)
        {
            max_ratio = ratio;
            worst     = i;
        }
    }
    if (max_ratio > 1.0)
    {
        std::cerr << "[" << name << "] FAILED at " << worst << ": got " << got[worst] << " ref "
                  << ref[worst] << " (diff/allow=" << max_ratio << ")\n";
        return false;
    }
    std::cout << "[" << name << "] PASSED (max_abs=" << max_abs << " max diff/allow=" << max_ratio
              << ")\n";
    return true;
}

// FP32 出力 vs double 参照。許容 = rel_tol * mag[i] + abs_tol (mag は絶対値和など「誤差の尺度」)。
inline bool check_f32_out(const char*                name,
                          const std::vector<float>&  got,
                          const std::vector<double>& ref,
                          const std::vector<double>& mag,
                          double                     rel_tol,
                          double                     abs_tol = 0.0)
{
    double max_ratio = 0.0;
    double max_abs   = 0.0;
    size_t worst     = 0;
    for (size_t i = 0; i < got.size(); ++i)
    {
        if (!std::isfinite(got[i]))
        {
            std::cerr << "[" << name << "] non-finite output at " << i << ": " << got[i] << "\n";
            return false;
        }
        const double diff  = std::fabs(static_cast<double>(got[i]) - ref[i]);
        const double allow = rel_tol * mag[i] + abs_tol;
        max_abs = std::max(max_abs, diff);
        const double ratio = (allow > 0.0) ? diff / allow : (diff > 0.0 ? 1e30 : 0.0);
        if (ratio > max_ratio)
        {
            max_ratio = ratio;
            worst     = i;
        }
    }
    if (max_ratio > 1.0)
    {
        std::cerr << "[" << name << "] FAILED at " << worst << ": got " << got[worst] << " ref "
                  << ref[worst] << " mag " << mag[worst] << " (diff/allow=" << max_ratio << ")\n";
        return false;
    }
    std::cout << "[" << name << "] PASSED (max_abs=" << max_abs << " max diff/allow=" << max_ratio
              << ")\n";
    return true;
}

// ---- ベンチ ----
// cudaEvent で fn を計測した中央値 (ms)。warmup 3・n=20 (A2-1 の部品ベンチ用。docs/testing.md の規約 warmup 5 / iters 50〜100 より軽い・計測表へ載せるときは条件を併記)。
template <typename F>
inline float bench_median_ms(F fn, int warmup = 3, int iters = 20)
{
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    for (int i = 0; i < warmup; ++i)
    {
        fn();
    }
    std::vector<float> t;
    for (int i = 0; i < iters; ++i)
    {
        CUDA_CHECK(cudaEventRecord(s));
        fn();
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
        t.push_back(ms);
    }
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

} // namespace dtu
} // namespace dollama
