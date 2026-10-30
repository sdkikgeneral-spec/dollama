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
#include "kernels/dit_reduce.cuh"
#include "kernels/utils.cuh"
#include "tests/dit_test_util.cuh"
#include <cstring>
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

// ----------------------------------------------------------------
// 凍結コピー: 8b1f92c (K2 stride 化) 以前の旧カーネル本体。
//   出典: commit 7c9462e の src/kernels/ln_modulate.cu (ln_modulate_kernel と launch_ln_modulate)。
//   ld 引数追加前のカーネル本体と起動部を写している (名前空間を frozen_7c9462e に変更)。
//   引数ガード (B/T/C <= 0 の早期 return 等) と公開ラッパは省いた (テストケースはガードに掛からない範囲)。編集しないこと。
//   現行の旧口・_ld 口 (ld = C) との bit 一致検査 (K2 合格基準 B=1 で新旧 bit 一致) の基準になる。
// ----------------------------------------------------------------
namespace frozen_7c9462e
{

static constexpr int LNM_THREADS = 256;

static __global__ void ln_modulate_kernel(const float* __restrict__ x,
                                          const float* __restrict__ shift,
                                          const float* __restrict__ scale,
                                          __half*      __restrict__ out,
                                          int   T,
                                          int   C,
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

    // パス 2: 分散 (平均からの偏差の 2 乗和)
    float sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x)
    {
        const float d = s_row[c] - mean;
        sq += d * d;
    }
    const float var     = dit_block_sum(sq, s_red) / static_cast<float>(C);
    const float inv_std = rsqrtf(var + eps);

    // パス 3: 正規化 + 変調 + FP16 化
    const float* sh = shift + static_cast<long long>(b) * C;
    const float* sc = scale + static_cast<long long>(b) * C;
    __half* orow = out + row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x)
    {
        const float xhat = (s_row[c] - mean) * inv_std;
        orow[c] = __float2half(xhat * (1.0f + sc[c]) + sh[c]);
    }
}

static void launch_ln_modulate(const float* d_x,
                               const float* d_shift,
                               const float* d_scale,
                               __half*      d_out,
                               int          B,
                               int          T,
                               int          C,
                               float        eps)
{
    const long long rows = static_cast<long long>(B) * T;
    ln_modulate_kernel<<<static_cast<unsigned>(rows), LNM_THREADS,
                         static_cast<size_t>(C) * sizeof(float)>>>(
        d_x, d_shift, d_scale, d_out, T, C, eps);
    CUDA_CHECK_KERNEL();
}

} // namespace frozen_7c9462e

// 凍結版 (7c9462e) vs 現行の旧口・_ld 口 (ld = C) を memcmp で bit 一致検査する (自己比較ではない)。
static bool run_ln_frozen_case(int B, int T, int C, unsigned seed)
{
    const std::vector<float> x     = dtu::make_massive(B * T, C, 2.7e5f, 100.0f, seed);
    const std::vector<float> shift = dtu::randn(static_cast<size_t>(B) * C, seed + 1, 50.0f);
    const std::vector<float> scale = dtu::randn(static_cast<size_t>(B) * C, seed + 2, 100.0f);
    float*  d_x     = dtu::upload(x);
    float*  d_shift = dtu::upload(shift);
    float*  d_scale = dtu::upload(scale);
    __half* d_f     = dtu::alloc_dev<__half>(x.size());
    __half* d_a     = dtu::alloc_dev<__half>(x.size());
    __half* d_b     = dtu::alloc_dev<__half>(x.size());
    frozen_7c9462e::launch_ln_modulate(d_x, d_shift, d_scale, d_f, B, T, C, 1e-6f);
    launch_ln_modulate(d_x, d_shift, d_scale, d_a, B, T, C, 1e-6f);
    launch_ln_modulate_ld(d_x, d_shift, d_scale, d_b, B, T, C, C, 1e-6f);
    const std::vector<__half> hf = dtu::download(d_f, x.size());
    const std::vector<__half> ha = dtu::download(d_a, x.size());
    const std::vector<__half> hb = dtu::download(d_b, x.size());
    bool ok = true;
    for (int k = 0; k < 2; ++k)
    {
        const std::vector<__half>& h = (k == 0) ? ha : hb;
        size_t first = x.size();
        for (size_t i = 0; i < x.size(); ++i)
        {
            if (std::memcmp(&h[i], &hf[i], sizeof(__half)) != 0)
            {
                first = i;
                break;
            }
        }
        const bool same = (first == x.size());
        std::cout << "[ln_modulate frozen(7c9462e) vs " << (k == 0 ? "old-port" : "ld-port(ld=C)")
                  << " bit-exact B=" << B << " T=" << T << " C=" << C << "] "
                  << (same ? "PASSED" : "FAILED");
        if (!same)
        {
            std::cout << " first diff idx=" << first << " frozen=" << __half2float(hf[first])
                      << " cur=" << __half2float(h[first]);
        }
        std::cout << "\n";
        ok = same && ok;
    }
    dtu::free_dev(d_x);
    dtu::free_dev(d_shift);
    dtu::free_dev(d_scale);
    dtu::free_dev(d_f);
    dtu::free_dev(d_a);
    dtu::free_dev(d_b);
    return ok;
}

static bool test_ln_modulate_frozen_bitexact()
{
    struct Cs
    {
        int B, T, C;
    };
    // C はブロック (256 スレッド) 境界をまたぐ値 (1/33/255/256/257/513/4097) と実形状 2048・上限近傍 12256。
    const Cs cases[] = {
        {1, 32, 2048}, {2, 32, 2048}, {3, 17, 2048}, {1, 1, 1},      {1, 5, 33},
        {2, 3, 255},   {1, 4, 256},   {2, 4, 257},   {1, 7, 513},    {2, 3, 4097},
        {1, 2, 12256}, {2, 64, 2048}, {1, 4096, 2048},
    };
    bool     ok   = true;
    unsigned seed = 1000;
    for (const Cs& c : cases)
    {
        ok = run_ln_frozen_case(c.B, c.T, c.C, seed) && ok;
        seed += 10;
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
    ok = dollama::test_ln_modulate_frozen_bitexact() && ok;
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
