// gated_residual_add 単体テスト + ベンチ (Anima A2-1)
// HAVE_CUDA 未定義時は [SKIP] で return 0。
//
// 参照: double で x + gate[b,c]*y。閾値は相対 (|x| + |gate*y|) * 2e-7 (FP32 fma 1 回の丸め ~6e-8 の余裕)。
// 入力: x は massive パターン (2 チャネル +-2.7e5・他 N(0,100))、gate は一部チャネルに 4.682e3 を含む、
//       y は FP16 版・FP32 版とも最大 ~710 級 (FP16 版は FP16 丸め済みのデコード値を参照にも使う)。
#include <iostream>
#include <vector>

#ifdef HAVE_CUDA
#include "kernels/gated_residual_add.cuh"
#include "tests/dit_test_util.cuh"
#endif

namespace dollama
{

#ifdef HAVE_CUDA

static std::vector<float> make_gate(int B, int C, unsigned seed)
{
    std::vector<float> g = dtu::randn(static_cast<size_t>(B) * C, seed, 1.0f);
    // block15 の norm2_gate 最大 4,682 を模す: 各 batch の 3 チャネルに大きな gate
    for (int b = 0; b < B; ++b)
    {
        g[static_cast<size_t>(b) * C + 0]     = 4682.0f;
        g[static_cast<size_t>(b) * C + C / 3] = -4000.0f * (b + 1);
        g[static_cast<size_t>(b) * C + C - 5] = 2500.0f;
    }
    return g;
}

template <bool Y_IS_HALF>
static bool run_case(const char* name, int B, int T, int C, unsigned seed)
{
    const size_t n = static_cast<size_t>(B) * T * C;
    std::vector<float> x    = dtu::make_massive(B * T, C, 2.7e5f, 100.0f, seed);
    std::vector<float> gate = make_gate(B, C, seed + 1);
    std::vector<float> y    = dtu::randn(n, seed + 2, 150.0f); // 最大 ~700 級

    std::vector<__half> yh;
    if (Y_IS_HALF)
    {
        yh = dtu::encode_half(y);
        y  = dtu::decode_half(yh); // 参照にも FP16 丸め済みの値を使う
    }

    // CPU 参照 (同じ加算を 2 回適用して accumulate も検査)
    std::vector<double> ref(n), mag(n);
    for (size_t i = 0; i < n; ++i)
    {
        const size_t row = i / C;
        const int    c   = static_cast<int>(i % C);
        const int    b   = static_cast<int>(row / T);
        const double gy  = static_cast<double>(gate[static_cast<size_t>(b) * C + c]) * y[i];
        ref[i] = x[i] + 2.0 * gy;
        mag[i] = std::fabs(static_cast<double>(x[i])) + 2.0 * std::fabs(gy);
    }

    float* d_x    = dtu::upload(x);
    float* d_gate = dtu::upload(gate);
    if (Y_IS_HALF)
    {
        __half* d_y = dtu::upload(yh);
        launch_gated_residual_add_f16(d_x, d_gate, d_y, B, T, C);
        launch_gated_residual_add_f16(d_x, d_gate, d_y, B, T, C);
        dtu::free_dev(d_y);
    }
    else
    {
        float* d_y = dtu::upload(y);
        launch_gated_residual_add_f32(d_x, d_gate, d_y, B, T, C);
        launch_gated_residual_add_f32(d_x, d_gate, d_y, B, T, C);
        dtu::free_dev(d_y);
    }
    const std::vector<float> got = dtu::download(d_x, n);
    dtu::free_dev(d_x);
    dtu::free_dev(d_gate);

    return dtu::check_f32_out(name, got, ref, mag, 2e-7);
}

static bool test_gated_residual_add()
{
    bool ok = true;
    ok = run_case<true>("gated_residual_add f16-y B2 T4096 C2048", 2, 4096, 2048, 1) && ok;
    ok = run_case<false>("gated_residual_add f32-y B2 T4096 C2048", 2, 4096, 2048, 2) && ok;
    ok = run_case<true>("gated_residual_add f16-y B2 T512 C1024", 2, 512, 1024, 3) && ok;
    ok = run_case<false>("gated_residual_add f32-y B1 T3 C7 (odd)", 1, 3, 7, 4) && ok;
    return ok;
}

static void bench_gated_residual_add()
{
    const int B = 2, T = 4096, C = 2048;
    const size_t n = static_cast<size_t>(B) * T * C;
    const std::vector<float> x = dtu::randn(n, 9, 100.0f);
    const std::vector<float> g = dtu::randn(static_cast<size_t>(B) * C, 10, 1.0f);
    const std::vector<__half> y = dtu::encode_half(dtu::randn(n, 11, 100.0f));
    float*  d_x = dtu::upload(x);
    float*  d_g = dtu::upload(g);
    __half* d_y = dtu::upload(y);
    const float ms = dtu::bench_median_ms([&]()
    {
        launch_gated_residual_add_f16(d_x, d_g, d_y, B, T, C);
    });
    const double bytes = static_cast<double>(n) * (2 * sizeof(float) + sizeof(__half));
    std::cout << "[bench_gated_residual_add] f16-y B=" << B << " T=" << T << " C=" << C
              << " median=" << ms << " ms BW=" << bytes / (ms * 1e-3) / 1e9 << " GB/s (N=20)\n";
    dtu::free_dev(d_x);
    dtu::free_dev(d_g);
    dtu::free_dev(d_y);
}

#endif // HAVE_CUDA

} // namespace dollama

int main()
{
#ifndef HAVE_CUDA
    std::cout << "[test_gated_residual_add] [SKIP] HAVE_CUDA undefined\n";
    return 0;
#else
    if (!dollama::test_gated_residual_add())
    {
        std::cerr << "[test_gated_residual_add] FAILED\n";
        return 1;
    }
    dollama::bench_gated_residual_add();
    std::cout << "[test_gated_residual_add] ALL PASSED\n";
    return 0;
#endif
}
