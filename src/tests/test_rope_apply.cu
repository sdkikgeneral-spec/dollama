// rope_apply 単体テスト + ベンチ (Anima A2-1)
// HAVE_CUDA 未定義時は [SKIP] で return 0。
//
// 参照: double。x*cos + rotate_half(x)*sin (rotate_half = 群内で (-x2, x1)・表は [S,Dh] FP32)。
// 閾値: FP16 出力の 1 ulp + 2e-6 * (|a*c| + |b*s|)。
// 入力: massive パターン (FP16 上限内に縮小: 4e4 を 2 チャネル。回転後も <= ~5.7e4 で FP16 に収まる)。
// 境界: DiT (B2 H16 S4096 Dh128 ペア距離 64)・adapter (S512 Dh64 ペア距離 32)・群化 (Dh128 ペア距離 32)・
//       恒等表 (cos=1,sin=0 → bit 不変)。
#include <iostream>
#include <vector>

#ifdef HAVE_CUDA
#include "kernels/rope_apply.cuh"
#include "tests/dit_test_util.cuh"
#endif

namespace dollama
{

#ifdef HAVE_CUDA

// [S, Dh] の cos/sin 表 (ホスト前計算の模擬)。群ごとに (Dh/groups) ... ではなく単純に
// 全幅表: angle(s,d) = s * theta^(-(d % half_dist)/half_dist)。前半・後半が複製される構造 (diffusers 同形)。
static void make_tables(int S, int Dh, int half_dist, double theta,
                        std::vector<float>& cs, std::vector<float>& sn)
{
    cs.resize(static_cast<size_t>(S) * Dh);
    sn.resize(static_cast<size_t>(S) * Dh);
    for (int s = 0; s < S; ++s)
    {
        for (int d = 0; d < Dh; ++d)
        {
            const double f   = std::pow(theta, -static_cast<double>(d % half_dist) / half_dist);
            const double ang = static_cast<double>(s) * f;
            cs[static_cast<size_t>(s) * Dh + d] = static_cast<float>(std::cos(ang));
            sn[static_cast<size_t>(s) * Dh + d] = static_cast<float>(std::sin(ang));
        }
    }
}

static bool run_case(const char* name, int B, int H, int S, int Dh, int half_dist, double theta,
                     bool identity, unsigned seed)
{
    const int rows = B * H * S;
    const std::vector<__half> xh = dtu::encode_half(dtu::make_massive(rows, Dh, 4.0e4f, 100.0f, seed));
    const std::vector<float>  x  = dtu::decode_half(xh);

    std::vector<float> cs, sn;
    make_tables(S, Dh, half_dist, theta, cs, sn);
    if (identity)
    {
        std::fill(cs.begin(), cs.end(), 1.0f);
        std::fill(sn.begin(), sn.end(), 0.0f);
    }

    std::vector<double> ref(x.size()), mag(x.size());
    for (int r = 0; r < rows; ++r)
    {
        const int s = r % S;
        for (int p = 0; p < Dh / 2; ++p)
        {
            const int g = p / half_dist;
            const int d = g * 2 * half_dist + (p % half_dist);
            const size_t xi = static_cast<size_t>(r) * Dh;
            const double a = x[xi + d];
            const double b = x[xi + d + half_dist];
            const size_t ti = static_cast<size_t>(s) * Dh + d;
            ref[xi + d]             = a * cs[ti] - b * sn[ti];
            ref[xi + d + half_dist] = b * cs[ti + half_dist] + a * sn[ti + half_dist];
            mag[xi + d]             = std::fabs(a * cs[ti]) + std::fabs(b * sn[ti]);
            mag[xi + d + half_dist] = std::fabs(b * cs[ti + half_dist]) + std::fabs(a * sn[ti + half_dist]);
        }
    }

    __half* d_x  = dtu::upload(xh);
    float*  d_cs = dtu::upload(cs);
    float*  d_sn = dtu::upload(sn);
    launch_rope_apply_f16(d_x, d_cs, d_sn, B, H, S, Dh, half_dist);
    const std::vector<__half> got_h = dtu::download(d_x, xh.size());
    dtu::free_dev(d_x);
    dtu::free_dev(d_cs);
    dtu::free_dev(d_sn);

    if (identity)
    {
        for (size_t i = 0; i < xh.size(); ++i)
        {
            if (dtu::half_bits(xh[i]) != dtu::half_bits(got_h[i]))
            {
                std::cerr << "[" << name << "] identity table changed element " << i << "\n";
                return false;
            }
        }
        std::cout << "[" << name << "] PASSED (bit-identical)\n";
        return true;
    }
    return dtu::check_half_out(name, dtu::decode_half(got_h), ref, mag, 1.0f, 2e-6);
}

static bool test_rope_apply()
{
    bool ok = true;
    ok = run_case("rope B2 H16 S4096 Dh128 half64 (DiT)", 2, 16, 4096, 128, 64, 4.28e4, false, 1) && ok;
    ok = run_case("rope B2 H16 S512 Dh64 half32 (adapter)", 2, 16, 512, 64, 32, 1.0e4, false, 2) && ok;
    ok = run_case("rope B1 H2 S8 Dh128 half32 (grouped)", 1, 2, 8, 128, 32, 1.0e4, false, 3) && ok;
    ok = run_case("rope identity B1 H4 S64 Dh128 half64", 1, 4, 64, 128, 64, 1.0e4, true, 4) && ok;
    return ok;
}

static void bench_rope_apply()
{
    const int B = 2, H = 16, S = 4096, Dh = 128;
    const size_t n = static_cast<size_t>(B) * H * S * Dh;
    std::vector<float> cs, sn;
    make_tables(S, Dh, Dh / 2, 4.28e4, cs, sn);
    const std::vector<__half> x = dtu::encode_half(dtu::randn(n, 5, 10.0f));
    __half* d_x  = dtu::upload(x);
    float*  d_cs = dtu::upload(cs);
    float*  d_sn = dtu::upload(sn);
    const float ms = dtu::bench_median_ms([&]()
    {
        launch_rope_apply_f16(d_x, d_cs, d_sn, B, H, S, Dh, Dh / 2);
    });
    const double bytes = 2.0 * static_cast<double>(n) * sizeof(__half); // 表は L2 に載る前提で無視
    std::cout << "[bench_rope_apply] B=" << B << " H=" << H << " S=" << S << " Dh=" << Dh << " median=" << ms
              << " ms BW=" << bytes / (ms * 1e-3) / 1e9 << " GB/s (N=20)\n";
    dtu::free_dev(d_x);
    dtu::free_dev(d_cs);
    dtu::free_dev(d_sn);
}

#endif // HAVE_CUDA

} // namespace dollama

int main()
{
#ifndef HAVE_CUDA
    std::cout << "[test_rope_apply] [SKIP] HAVE_CUDA undefined\n";
    return 0;
#else
    if (!dollama::test_rope_apply())
    {
        std::cerr << "[test_rope_apply] FAILED\n";
        return 1;
    }
    dollama::bench_rope_apply();
    std::cout << "[test_rope_apply] ALL PASSED\n";
    return 0;
#endif
}
