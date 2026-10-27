// ln_modulate 単体テスト + ベンチ (Anima A2-1)
// HAVE_CUDA undefined時は [SKIP] で return 0。
//
// 参照: double の 2 パス LayerNorm (eps 1e-6・affine なし) + (1+scale) * xhat + shift。
// 閾値: FP16 出力の 1 ulp + 2e-6 * (項の絶対値和)。絶対 1e-3 は出力レンジ (最大 ~480) で不成立。
// 入力: massive activation パターン (2 チャネル +-2.7e5・他 N(0,100)) を全ケースに含む。
#include <iostream>
#include <vector>

#ifdef HAVE_CUDA
#include "kernels/ln_modulate.cuh"
#include "tests/dit_test_util.cuh"
#endif

namespace dollama
{

#ifdef HAVE_CUDA

struct LnRef
{
    std::vector<double> out;
    std::vector<double> mag; // |xhat*(1+s)| + |shift|
};

static LnRef cpu_ln_modulate(const std::vector<float>& x,
                             const std::vector<float>& shift,
                             const std::vector<float>& scale,
                             int B, int T, int C, double eps)
{
    LnRef r;
    r.out.resize(x.size());
    r.mag.resize(x.size());
    for (int row = 0; row < B * T; ++row)
    {
        const int b = row / T;
        const size_t base = static_cast<size_t>(row) * C;
        double mean = 0.0;
        for (int c = 0; c < C; ++c)
        {
            mean += x[base + c];
        }
        mean /= C;
        double var = 0.0;
        for (int c = 0; c < C; ++c)
        {
            const double d = x[base + c] - mean;
            var += d * d;
        }
        var /= C;
        const double inv = 1.0 / std::sqrt(var + eps);
        for (int c = 0; c < C; ++c)
        {
            const double xhat = (x[base + c] - mean) * inv;
            const double sc   = scale[static_cast<size_t>(b) * C + c];
            const double sh   = shift[static_cast<size_t>(b) * C + c];
            r.out[base + c] = xhat * (1.0 + sc) + sh;
            r.mag[base + c] = std::fabs(xhat * (1.0 + sc)) + std::fabs(sh);
        }
    }
    return r;
}

static bool run_case(const char* name, int B, int T, int C,
                     const std::vector<float>& x, unsigned seed, double abs_tol)
{
    const std::vector<float> shift = dtu::randn(static_cast<size_t>(B) * C, seed + 1, 5.0f);
    const std::vector<float> scale = dtu::randn(static_cast<size_t>(B) * C, seed + 2, 0.5f);

    float*  d_x     = dtu::upload(x);
    float*  d_shift = dtu::upload(shift);
    float*  d_scale = dtu::upload(scale);
    __half* d_out   = dtu::alloc_dev<__half>(x.size());

    launch_ln_modulate(d_x, d_shift, d_scale, d_out, B, T, C, 1e-6f);
    const std::vector<float> got = dtu::decode_half(dtu::download(d_out, x.size()));

    dtu::free_dev(d_x);
    dtu::free_dev(d_shift);
    dtu::free_dev(d_scale);
    dtu::free_dev(d_out);

    const LnRef ref = cpu_ln_modulate(x, shift, scale, B, T, C, 1e-6);
    return dtu::check_half_out(name, got, ref.out, ref.mag, 1.0f, 2e-6, abs_tol);
}

static bool test_ln_modulate_massive()
{
    struct Case
    {
        int B, T, C;
        const char* name;
    };
    const Case cases[] = {
        {1, 16, 2048, "ln_modulate_massive B1 T16 C2048"},
        {2, 4096, 2048, "ln_modulate_massive B2 T4096 C2048 (DiT block)"},
        {2, 512, 1024, "ln_modulate_massive B2 T512 C1024 (adapter)"},
        {2, 7, 64, "ln_modulate_massive B2 T7 C64 (small)"},
    };
    bool ok = true;
    unsigned seed = 100;
    for (const Case& c : cases)
    {
        const std::vector<float> x = dtu::make_massive(c.B * c.T, c.C, 2.7e5f, 100.0f, seed);
        ok = run_case(c.name, c.B, c.T, c.C, x, seed, 0.0) && ok;
        seed += 10;
    }
    return ok;
}

// 平均が分散より遥かに大きい入力 (x = 1e4 + N(0,1))。1 パス E[x^2]-E[x]^2 では var が誤差 (~数) に埋もれて
// 壊れるが、2 パスなら正しい。FP32 総和の平均誤差 (~5e-4) 分だけ abs_tol を緩める。
static bool test_ln_modulate_offset()
{
    const int B = 2, T = 32, C = 2048;
    const std::vector<float> x = dtu::randn(static_cast<size_t>(B) * T * C, 777, 1.0f, 1.0e4f);
    return run_case("ln_modulate_offset (two-pass)", B, T, C, x, 777, 5e-3);
}

// 全チャネル同値の行 (var=0): xhat=0 → out=shift。eps が NaN を防ぐ。
static bool test_ln_modulate_constant_row()
{
    const int B = 1, T = 4, C = 2048;
    std::vector<float> x(static_cast<size_t>(B) * T * C, 123.0f);
    return run_case("ln_modulate_constant_row", B, T, C, x, 31, 0.0);
}

// K2: stride (ld) 口。[B,3C] chunk 配置 (shift = base, scale = base + C, 2C 以降は gate 相当で
// ln_modulate は読まない・ld = 3C) を CPU 参照と照合。
// 実モデル値域: shift 最大 ~200・scale 最大 ~850・massive チャネルの scale は 1800 まで振り
// (xhat ~32 なので出力 ~5.7e4 = FP16 上限 6.55e4 近傍)・入力は massive 行 2.7e5。
// 非有限出力 (inf) は check_half_out が FAIL にする。
static bool test_ln_modulate_ld_chunk()
{
    const int B = 2, T = 64, C = 2048, ld = 3 * C;
    const std::vector<float> x = dtu::make_massive(B * T, C, 2.7e5f, 100.0f, 900);
    std::vector<float> buf = dtu::randn(static_cast<size_t>(B) * ld, 901, 20.0f);
    for (int b = 0; b < B; ++b)
    {
        float* base = buf.data() + static_cast<size_t>(b) * ld;
        for (int c = 0; c < C; ++c)
        {
            base[C + c] *= 5.0f; // 通常チャネルの scale は sigma 100
        }
        base[7]           = 200.0f;
        base[C + 9]       = 850.0f;
        base[C + C / 3]   = 1800.0f;
        base[C + (C - 5)] = -1800.0f;
        base[2 * C + 3]   = 1234.0f; // gate 領域 (読まれても結果に影響しないこと)
    }
    std::vector<float> shift(static_cast<size_t>(B) * C), scale(static_cast<size_t>(B) * C);
    for (int b = 0; b < B; ++b)
    {
        for (int c = 0; c < C; ++c)
        {
            shift[static_cast<size_t>(b) * C + c] = buf[static_cast<size_t>(b) * ld + c];
            scale[static_cast<size_t>(b) * C + c] = buf[static_cast<size_t>(b) * ld + C + c];
        }
    }
    float*  d_x   = dtu::upload(x);
    float*  d_buf = dtu::upload(buf);
    __half* d_out = dtu::alloc_dev<__half>(x.size());
    launch_ln_modulate_ld(d_x, d_buf, d_buf + C, d_out, B, T, C, ld, 1e-6f);
    const std::vector<float> got = dtu::decode_half(dtu::download(d_out, x.size()));
    dtu::free_dev(d_x);
    dtu::free_dev(d_buf);
    dtu::free_dev(d_out);
    const LnRef ref = cpu_ln_modulate(x, shift, scale, B, T, C, 1e-6);
    return dtu::check_half_out("ln_modulate_ld chunk B2 T64 C2048 ld=3C (real range)", got, ref.out,
                               ref.mag, 1.0f, 2e-6, 0.0);
}

// 旧口 (ld = C ラッパ) と新口 (ld = C 明示) が B=1 / B=2 とも bit 一致。
static bool test_ln_modulate_ld_old_vs_new()
{
    bool ok = true;
    for (int B = 1; B <= 2; ++B)
    {
        const int T = 32, C = 2048;
        const std::vector<float> x     = dtu::make_massive(B * T, C, 2.7e5f, 100.0f, 950 + B);
        const std::vector<float> shift = dtu::randn(static_cast<size_t>(B) * C, 960 + B, 50.0f);
        const std::vector<float> scale = dtu::randn(static_cast<size_t>(B) * C, 970 + B, 100.0f);
        float*  d_x     = dtu::upload(x);
        float*  d_shift = dtu::upload(shift);
        float*  d_scale = dtu::upload(scale);
        __half* d_a     = dtu::alloc_dev<__half>(x.size());
        __half* d_b     = dtu::alloc_dev<__half>(x.size());
        launch_ln_modulate(d_x, d_shift, d_scale, d_a, B, T, C, 1e-6f);
        launch_ln_modulate_ld(d_x, d_shift, d_scale, d_b, B, T, C, C, 1e-6f);
        const std::vector<__half> ha = dtu::download(d_a, x.size());
        const std::vector<__half> hb = dtu::download(d_b, x.size());
        const bool same = std::memcmp(ha.data(), hb.data(), ha.size() * sizeof(__half)) == 0;
        std::cout << "[ln_modulate_ld old-vs-new bit-exact B=" << B << "] "
                  << (same ? "PASSED" : "FAILED") << "\n";
        ok = same && ok;
        dtu::free_dev(d_x);
        dtu::free_dev(d_shift);
        dtu::free_dev(d_scale);
        dtu::free_dev(d_a);
        dtu::free_dev(d_b);
    }
    return ok;
}

static void bench_ln_modulate()
{
    const int B = 2, T = 4096, C = 2048;
    const std::vector<float> x = dtu::make_massive(B * T, C, 2.7e5f, 100.0f, 5);
    const std::vector<float> sh(static_cast<size_t>(B) * C, 0.1f);
    const std::vector<float> sc(static_cast<size_t>(B) * C, 0.2f);
    float*  d_x   = dtu::upload(x);
    float*  d_sh  = dtu::upload(sh);
    float*  d_sc  = dtu::upload(sc);
    __half* d_out = dtu::alloc_dev<__half>(x.size());
    const float ms = dtu::bench_median_ms([&]()
    {
        launch_ln_modulate(d_x, d_sh, d_sc, d_out, B, T, C);
    });
    const double bytes = static_cast<double>(x.size()) * (sizeof(float) + sizeof(__half));
    std::cout << "[bench_ln_modulate] B=" << B << " T=" << T << " C=" << C << " median=" << ms
              << " ms BW=" << bytes / (ms * 1e-3) / 1e9 << " GB/s (N=20)\n";
    dtu::free_dev(d_x);
    dtu::free_dev(d_sh);
    dtu::free_dev(d_sc);
    dtu::free_dev(d_out);
}

#endif // HAVE_CUDA

} // namespace dollama

int main()
{
#ifndef HAVE_CUDA
    std::cout << "[test_ln_modulate] [SKIP] HAVE_CUDA undefined\n";
    return 0;
#else
    bool ok = true;
    ok = dollama::test_ln_modulate_massive() && ok;
    ok = dollama::test_ln_modulate_offset() && ok;
    ok = dollama::test_ln_modulate_constant_row() && ok;
    ok = dollama::test_ln_modulate_ld_chunk() && ok;
    ok = dollama::test_ln_modulate_ld_old_vs_new() && ok;
    if (!ok)
    {
        std::cerr << "[test_ln_modulate] FAILED\n";
        return 1;
    }
    dollama::bench_ln_modulate();
    std::cout << "[test_ln_modulate] ALL PASSED\n";
    return 0;
#endif
}
