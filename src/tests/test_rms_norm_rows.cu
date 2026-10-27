// rms_norm_rows 単体テスト + ベンチ (Anima A2-1)
// HAVE_CUDA 未定義時は [SKIP] で return 0。
//
// 参照: double。out = x * rsqrt(mean(x^2) + eps) * w (全零行は 0)。
// 閾値: FP16 出力は 1 ulp (+ FP32 合計の相対誤差 ~1e-6 は ulp の 1/500 で吸収)、FP32 出力は相対 1e-6。
// 入力: massive パターン。FP16 入力は 2.7e5 を表現できないので FP16 上限内 (6e4) に縮小。
//       FP32 版 (embedded_timestep 想定・幅 2048) は 2.7e5 をそのまま使う。
// 境界: 幅 64/128 (warp 版・qk-norm) と 1024/2048 (block 版)・全零行・eps=0 の全零行・weight=nullptr・in-place。
#include <iostream>
#include <vector>

#ifdef HAVE_CUDA
#include "kernels/rms_norm_rows.cuh"
#include "tests/dit_test_util.cuh"
#endif

namespace dollama
{

#ifdef HAVE_CUDA

// 全零にする行 (散在)。
static bool is_zero_row(long long r)
{
    return (r % 7 == 3) || r == 0;
}

static void zero_rows(std::vector<float>& x, long long rows, int C)
{
    for (long long r = 0; r < rows; ++r)
    {
        if (is_zero_row(r))
        {
            for (int c = 0; c < C; ++c)
            {
                x[static_cast<size_t>(r) * C + c] = 0.0f;
            }
        }
    }
}

static void cpu_rms(const std::vector<float>& x, const std::vector<float>* w, long long rows, int C,
                    double eps, std::vector<double>& out, std::vector<double>& mag)
{
    out.assign(x.size(), 0.0);
    mag.assign(x.size(), 0.0);
    for (long long r = 0; r < rows; ++r)
    {
        const size_t base = static_cast<size_t>(r) * C;
        double ss = 0.0;
        for (int c = 0; c < C; ++c)
        {
            ss += static_cast<double>(x[base + c]) * x[base + c];
        }
        const double inv = (ss > 0.0) ? 1.0 / std::sqrt(ss / C + eps) : 0.0;
        for (int c = 0; c < C; ++c)
        {
            const double wv = (w != nullptr) ? (*w)[c] : 1.0;
            out[base + c] = x[base + c] * inv * wv;
            mag[base + c] = std::fabs(out[base + c]);
        }
    }
}

// 全零行が 0 (NaN でない) ことを直接確認。
static bool zero_rows_are_zero(const char* name, const std::vector<float>& got, long long rows, int C)
{
    for (long long r = 0; r < rows; ++r)
    {
        if (!is_zero_row(r))
        {
            continue;
        }
        for (int c = 0; c < C; ++c)
        {
            const float v = got[static_cast<size_t>(r) * C + c];
            if (!(v == 0.0f)) // NaN も弾く
            {
                std::cerr << "[" << name << "] zero row " << r << " not zero at c=" << c << ": " << v << "\n";
                return false;
            }
        }
    }
    return true;
}

enum class WMode { Half, Float, None };

static bool run_f16_case(const char* name, long long rows, int C, WMode wm, float eps, bool inplace,
                         unsigned seed)
{
    std::vector<float> xf = dtu::make_massive(static_cast<int>(rows), C, 6.0e4f, 100.0f, seed);
    zero_rows(xf, rows, C);
    const std::vector<__half> xh = dtu::encode_half(xf);
    const std::vector<float>  x  = dtu::decode_half(xh);

    std::vector<float> w;
    std::vector<__half> wh;
    if (wm != WMode::None)
    {
        w = dtu::randn(C, seed + 1, 0.5f, 1.0f);
        if (wm == WMode::Half)
        {
            wh = dtu::encode_half(w);
            w  = dtu::decode_half(wh);
        }
    }

    std::vector<double> ref, mag;
    cpu_rms(x, (wm == WMode::None) ? nullptr : &w, rows, C, eps, ref, mag);

    __half* d_in  = dtu::upload(xh);
    __half* d_out = inplace ? d_in : dtu::alloc_dev<__half>(xh.size());
    if (wm == WMode::Half)
    {
        __half* d_w = dtu::upload(wh);
        launch_rms_norm_rows_f16(d_in, d_w, d_out, rows, C, eps);
        dtu::free_dev(d_w);
    }
    else if (wm == WMode::Float)
    {
        float* d_w = dtu::upload(w);
        launch_rms_norm_rows_f16_wf32(d_in, d_w, d_out, rows, C, eps);
        dtu::free_dev(d_w);
    }
    else
    {
        launch_rms_norm_rows_f16(d_in, nullptr, d_out, rows, C, eps);
    }
    const std::vector<float> got = dtu::decode_half(dtu::download(d_out, xh.size()));
    dtu::free_dev(d_in);
    if (!inplace)
    {
        dtu::free_dev(d_out);
    }

    if (!zero_rows_are_zero(name, got, rows, C))
    {
        return false;
    }
    return dtu::check_half_out(name, got, ref, std::vector<double>(), 1.0f, 0.0);
}

static bool run_f32_case(const char* name, long long rows, int C, float eps, unsigned seed)
{
    std::vector<float> x = dtu::make_massive(static_cast<int>(rows), C, 2.7e5f, 100.0f, seed);
    zero_rows(x, rows, C);
    const std::vector<float> w = dtu::randn(C, seed + 1, 0.5f, 1.0f);

    std::vector<double> ref, mag;
    cpu_rms(x, &w, rows, C, eps, ref, mag);

    float* d_in  = dtu::upload(x);
    float* d_w   = dtu::upload(w);
    float* d_out = dtu::alloc_dev<float>(x.size());
    launch_rms_norm_rows_f32(d_in, d_w, d_out, rows, C, eps);
    const std::vector<float> got = dtu::download(d_out, x.size());
    dtu::free_dev(d_in);
    dtu::free_dev(d_w);
    dtu::free_dev(d_out);

    if (!zero_rows_are_zero(name, got, rows, C))
    {
        return false;
    }
    return dtu::check_f32_out(name, got, ref, mag, 1e-6);
}

static bool test_rms_norm_rows()
{
    bool ok = true;
    // qk-norm (head 単位): DiT Dh=128 (rows = B*S*H の縮小版)・adapter Dh=64
    ok = run_f16_case("rms f16 C128 rows16384 w=f16 (DiT qk)", 16384, 128, WMode::Half, 1e-5f, false, 1) && ok;
    ok = run_f16_case("rms f16 C64 rows8192 w=f16 (adapter qk)", 8192, 64, WMode::Half, 1e-6f, false, 2) && ok;
    // adapter pre-norm 1024 / DiT 幅 2048
    ok = run_f16_case("rms f16 C1024 rows1024 w=f32", 1024, 1024, WMode::Float, 1e-6f, false, 3) && ok;
    ok = run_f16_case("rms f16 C2048 rows512 w=f16", 512, 2048, WMode::Half, 1e-6f, false, 4) && ok;
    // weight なし・in-place・eps=0 でも全零行は 0 (NaN 不可)
    ok = run_f16_case("rms f16 C128 no-weight in-place", 256, 128, WMode::None, 1e-6f, true, 5) && ok;
    ok = run_f16_case("rms f16 C2048 eps=0 zero-rows", 64, 2048, WMode::Half, 0.0f, false, 6) && ok;
    // 非 32 倍数・非 2 冪幅
    ok = run_f16_case("rms f16 C100 (non-pow2 warp path)", 99, 100, WMode::Half, 1e-6f, false, 7) && ok;
    ok = run_f16_case("rms f16 C300 (non-pow2 block path)", 33, 300, WMode::Float, 1e-6f, false, 8) && ok;
    // FP32 版 (embedded_timestep・幅 2048・massive 2.7e5)
    ok = run_f32_case("rms f32 C2048 rows16 (embedded_timestep)", 16, 2048, 1e-6f, 9) && ok;
    ok = run_f32_case("rms f32 C2048 eps=0 zero-rows", 16, 2048, 0.0f, 10) && ok;
    return ok;
}

static void bench_one(const char* label, long long rows, int C)
{
    const std::vector<__half> x = dtu::encode_half(dtu::randn(static_cast<size_t>(rows) * C, 1, 1.0f));
    const std::vector<__half> w(C, __float2half(1.0f));
    __half* d_in  = dtu::upload(x);
    __half* d_w   = dtu::upload(w);
    __half* d_out = dtu::alloc_dev<__half>(x.size());
    const float ms = dtu::bench_median_ms([&]()
    {
        launch_rms_norm_rows_f16(d_in, d_w, d_out, rows, C, 1e-6f);
    });
    const double bytes = 2.0 * static_cast<double>(x.size()) * sizeof(__half);
    std::cout << "[bench_rms_norm_rows] " << label << " rows=" << rows << " C=" << C << " median=" << ms
              << " ms BW=" << bytes / (ms * 1e-3) / 1e9 << " GB/s (N=20)\n";
    dtu::free_dev(d_in);
    dtu::free_dev(d_w);
    dtu::free_dev(d_out);
}

static void bench_rms_norm_rows()
{
    bench_one("qk-norm B2 S4096 H16 Dh128", 2LL * 4096 * 16, 128);
    bench_one("qk-norm B2 S512 H16 Dh64", 2LL * 512 * 16, 64);
    bench_one("pre-norm B2 T512 C1024", 2LL * 512, 1024);
    bench_one("width2048 B2 T4096", 2LL * 4096, 2048);
}

#endif // HAVE_CUDA

} // namespace dollama

int main()
{
#ifndef HAVE_CUDA
    std::cout << "[test_rms_norm_rows] [SKIP] HAVE_CUDA undefined\n";
    return 0;
#else
    if (!dollama::test_rms_norm_rows())
    {
        std::cerr << "[test_rms_norm_rows] FAILED\n";
        return 1;
    }
    dollama::bench_rms_norm_rows();
    std::cout << "[test_rms_norm_rows] ALL PASSED\n";
    return 0;
#endif
}
