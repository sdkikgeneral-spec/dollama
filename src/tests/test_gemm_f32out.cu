// launch_gemm_fp16_out_f32 / launch_gemm_f32_pure 単体テスト + ベンチ (Anima A2-1)
// HAVE_CUDA 未定義時は [SKIP] で return 0。
//
// 参照: double 蓄積の CPU GEMM (入力は FP16 丸め後のデコード値 = カーネル誤差だけを測る)。
// 閾値 (出力が FP32 なので FP16 出力用の 1e-2*sqrt(K) ではなく Sum|a*b| に対する相対で測る):
//   FP16 in / FP32 out : |err| <= 1e-5 * Sum_k |a*b|   (FP32 蓄積の丸めのみ。FP16 出力丸め ~5e-4 とは桁が違う)
//   純 FP32 (PEDANTIC)  : |err| <= 4e-6 * sqrt(K/2048) * Sum_k |a*b|  (K4 で 5e-6 から締めた。TF32 だと ~1e-5 〜 1e-4 で FAIL する)
//     根拠: FP32 蓄積誤差の確率的上界 ~ sqrt(K) * 単位丸め(6e-8) * Sum|ab| = K=2048 で ~2.7e-6 (最悪線形上界は K*u = 1.2e-4 だが
//     実際の丸めは符号がばらつく)。cuBLAS の実測が未確定のため 4e-6 は暫定値 = 研究機で落ちたら実測 max diff/allow を見て
//     再調整する (締めすぎで落ちた場合は 5e-6 へ戻してよい・TF32 検出力 (1e-5 以上) は保つこと)。
// 入力: A は massive パターン (FP16 版は 6e4・FP32 版は 2.7e5 を 2 チャネル・他 N(0,100))。
// 境界: M=B(=2) の小 GEMM (AdaLN-LoRA 形状 K=2048/N=256 等)・大 M (8192, 行サンプリング検査)・transB 両方・beta=1。
#include <iostream>
#include <vector>

#ifdef HAVE_CUDA
#include "kernels/gemm.cuh"
#include "tests/dit_test_util.cuh"
#endif

namespace dollama
{

#ifdef HAVE_CUDA

// 検査する行 (M が大きいときは等間隔 16 行)。
static std::vector<int> pick_rows(int M)
{
    std::vector<int> r;
    if (M <= 64)
    {
        for (int i = 0; i < M; ++i)
        {
            r.push_back(i);
        }
    }
    else
    {
        for (int i = 0; i < 16; ++i)
        {
            r.push_back(static_cast<int>(static_cast<long long>(i) * (M - 1) / 15));
        }
    }
    return r;
}

// 参照 (選択行のみ)。got/ref/mag を選択行 x N の並びで返す。
static void cpu_ref_rows(const std::vector<float>& A, const std::vector<float>& Bm,
                         const std::vector<float>& C0, const std::vector<float>& got_full,
                         int M, int N, int K, float alpha, float beta, bool transB,
                         std::vector<float>& got, std::vector<double>& ref, std::vector<double>& mag)
{
    (void)M;
    for (int i : pick_rows(M))
    {
        for (int j = 0; j < N; ++j)
        {
            double acc = 0.0, absacc = 0.0;
            for (int k = 0; k < K; ++k)
            {
                const double a = A[static_cast<size_t>(i) * K + k];
                const double b = transB ? Bm[static_cast<size_t>(j) * K + k] : Bm[static_cast<size_t>(k) * N + j];
                acc += a * b;
                absacc += std::fabs(a * b);
            }
            const size_t o = static_cast<size_t>(i) * N + j;
            double c0 = (beta != 0.0f) ? static_cast<double>(C0[o]) : 0.0;
            ref.push_back(static_cast<double>(alpha) * acc + static_cast<double>(beta) * c0);
            mag.push_back(std::fabs(static_cast<double>(alpha)) * absacc + std::fabs(static_cast<double>(beta) * c0));
            got.push_back(got_full[o]);
        }
    }
}

static bool run_f16_case(const char* name, int M, int N, int K, bool transB, float alpha, float beta, unsigned seed)
{
    const std::vector<__half> Ah = dtu::encode_half(dtu::make_massive(M, K, 6.0e4f, 100.0f, seed));
    const std::vector<__half> Bh = dtu::encode_half(dtu::randn(static_cast<size_t>(N) * K, seed + 1, 0.05f));
    const std::vector<float>  A  = dtu::decode_half(Ah);
    const std::vector<float>  Bm = dtu::decode_half(Bh);
    const std::vector<float>  C0 = dtu::randn(static_cast<size_t>(M) * N, seed + 2, 1000.0f);

    __half* d_A = dtu::upload(Ah);
    __half* d_B = dtu::upload(Bh);
    float*  d_C = dtu::upload(C0); // beta=0 でも初期値入り (読まれないことの確認を兼ねる)
    launch_gemm_fp16_out_f32(d_A, d_B, d_C, M, N, K, alpha, beta, transB);
    const std::vector<float> C = dtu::download(d_C, static_cast<size_t>(M) * N);
    dtu::free_dev(d_A);
    dtu::free_dev(d_B);
    dtu::free_dev(d_C);

    std::vector<float> got;
    std::vector<double> ref, mag;
    cpu_ref_rows(A, Bm, C0, C, M, N, K, alpha, beta, transB, got, ref, mag);
    return dtu::check_f32_out(name, got, ref, mag, 1e-5);
}

static bool run_f32_case(const char* name, int M, int N, int K, bool transB, float alpha, float beta, unsigned seed)
{
    const std::vector<float> A  = dtu::make_massive(M, K, 2.7e5f, 100.0f, seed);
    const std::vector<float> Bm = dtu::randn(static_cast<size_t>(N) * K, seed + 1, 0.05f);
    const std::vector<float> C0 = dtu::randn(static_cast<size_t>(M) * N, seed + 2, 1000.0f);

    float* d_A = dtu::upload(A);
    float* d_B = dtu::upload(Bm);
    float* d_C = dtu::upload(C0);
    launch_gemm_f32_pure(d_A, d_B, d_C, M, N, K, alpha, beta, transB);
    const std::vector<float> C = dtu::download(d_C, static_cast<size_t>(M) * N);
    dtu::free_dev(d_A);
    dtu::free_dev(d_B);
    dtu::free_dev(d_C);

    std::vector<float> got;
    std::vector<double> ref, mag;
    cpu_ref_rows(A, Bm, C0, C, M, N, K, alpha, beta, transB, got, ref, mag);
    // 閾値は 4e-6 * sqrt(K/2048) (ファイル冒頭の根拠を参照・暫定)。K=2048 で 4e-6、K=8192 で 8e-6。
    // 一旦 5e-7 は正しい実装でも落ちた (順序依存丸め) ので、それより上かつ旧 5e-6 より下の中間に置く。
    const double tol = 4e-6 * std::sqrt(static_cast<double>(K) / 2048.0);
    return dtu::check_f32_out(name, got, ref, mag, tol);
}

static bool test_gemm_f32out()
{
    bool ok = true;
    // FP16 in / FP32 out
    ok = run_f16_case("gemm_fp16_out_f32 M2 N256 K2048 transB (AdaLN linear_1)", 2, 256, 2048, true, 1.0f, 0.0f, 1) && ok;
    ok = run_f16_case("gemm_fp16_out_f32 M2 N6144 K256 transB (AdaLN linear_2)", 2, 6144, 256, true, 1.0f, 0.0f, 2) && ok;
    ok = run_f16_case("gemm_fp16_out_f32 M8192 N2048 K2048 transB (to_out)", 8192, 2048, 2048, true, 1.0f, 0.0f, 3) && ok;
    ok = run_f16_case("gemm_fp16_out_f32 M1024 N2048 K8192 transB (ff down)", 1024, 2048, 8192, true, 1.0f, 0.0f, 4) && ok;
    ok = run_f16_case("gemm_fp16_out_f32 M64 N512 K1024 no-transB", 64, 512, 1024, false, 1.0f, 0.0f, 5) && ok;
    ok = run_f16_case("gemm_fp16_out_f32 M64 N2048 K2048 transB alpha0.5 beta1", 64, 2048, 2048, true, 0.5f, 1.0f, 6) && ok;
    // 純 FP32
    ok = run_f32_case("gemm_f32_pure M2 N256 K2048 transB", 2, 256, 2048, true, 1.0f, 0.0f, 11) && ok;
    ok = run_f32_case("gemm_f32_pure M2 N6144 K256 transB", 2, 6144, 256, true, 1.0f, 0.0f, 12) && ok;
    ok = run_f32_case("gemm_f32_pure M2 N2048 K2048 transB (no-TF32 check)", 2, 2048, 2048, true, 1.0f, 0.0f, 13) && ok;
    // K4: M=1,2 (DiT の AdaLN 変調 = 1 token 相当) の double 参照ケース。pick_rows が全行を検査する
    ok = run_f32_case("gemm_f32_pure M1 N256 K2048 transB (M=1)", 1, 256, 2048, true, 1.0f, 0.0f, 16) && ok;
    ok = run_f32_case("gemm_f32_pure M1 N6144 K256 transB (M=1)", 1, 6144, 256, true, 1.0f, 0.0f, 17) && ok;
    ok = run_f32_case("gemm_f32_pure M1 N2048 K2048 no-transB (M=1)", 1, 2048, 2048, false, 1.0f, 0.0f, 18) && ok;
    ok = run_f32_case("gemm_f32_pure M2 N512 K8192 transB (long K)", 2, 512, 8192, true, 1.0f, 0.0f, 19) && ok;
    ok = run_f32_case("gemm_f32_pure M2 N2048 K2048 no-transB beta1", 2, 2048, 2048, false, 1.0f, 1.0f, 20) && ok;
    ok = run_f32_case("gemm_f32_pure M16 N512 K1024 no-transB", 16, 512, 1024, false, 1.0f, 0.0f, 14) && ok;
    ok = run_f32_case("gemm_f32_pure M16 N512 K1024 transB beta1", 16, 512, 1024, true, 1.0f, 1.0f, 15) && ok;
    return ok;
}

static void bench_gemm_f32out()
{
    {
        const int M = 8192, N = 2048, K = 2048;
        const std::vector<__half> A = dtu::encode_half(dtu::randn(static_cast<size_t>(M) * K, 1, 1.0f));
        const std::vector<__half> B = dtu::encode_half(dtu::randn(static_cast<size_t>(N) * K, 2, 0.05f));
        __half* d_A = dtu::upload(A);
        __half* d_B = dtu::upload(B);
        float*  d_C = dtu::alloc_dev<float>(static_cast<size_t>(M) * N);
        const float ms = dtu::bench_median_ms([&]()
        {
            launch_gemm_fp16_out_f32(d_A, d_B, d_C, M, N, K, 1.0f, 0.0f, true);
        });
        std::cout << "[bench_gemm_f32out] fp16->f32 M=" << M << " N=" << N << " K=" << K << " median=" << ms
                  << " ms " << 2.0 * M * N * K / (ms * 1e-3) / 1e9 << " GFLOPS (N=20)\n";
        dtu::free_dev(d_A);
        dtu::free_dev(d_B);
        dtu::free_dev(d_C);
    }
    {
        const int M = 2, N = 6144, K = 256;
        const std::vector<float> A = dtu::randn(static_cast<size_t>(M) * K, 3, 1.0f);
        const std::vector<float> B = dtu::randn(static_cast<size_t>(N) * K, 4, 0.05f);
        float* d_A = dtu::upload(A);
        float* d_B = dtu::upload(B);
        float* d_C = dtu::alloc_dev<float>(static_cast<size_t>(M) * N);
        const float ms = dtu::bench_median_ms([&]()
        {
            launch_gemm_f32_pure(d_A, d_B, d_C, M, N, K, 1.0f, 0.0f, true);
        });
        std::cout << "[bench_gemm_f32out] f32_pure M=" << M << " N=" << N << " K=" << K << " median=" << ms
                  << " ms " << 2.0 * M * N * K / (ms * 1e-3) / 1e9 << " GFLOPS (N=20)\n";
        dtu::free_dev(d_A);
        dtu::free_dev(d_B);
        dtu::free_dev(d_C);
    }
}

#endif // HAVE_CUDA

} // namespace dollama

int main()
{
#ifndef HAVE_CUDA
    std::cout << "[test_gemm_f32out] [SKIP] HAVE_CUDA undefined\n";
    return 0;
#else
    if (!dollama::test_gemm_f32out())
    {
        std::cerr << "[test_gemm_f32out] FAILED\n";
        return 1;
    }
    dollama::bench_gemm_f32out();
    std::cout << "[test_gemm_f32out] ALL PASSED\n";
    return 0;
#endif
}
