// dit_misc 単体テスト + ベンチ (Anima A2-1)
//   FP16->FP32 変換 / plain add (既存 launch_add の再確認) / embedding gather /
//   timestep embedding FP32 版 / split・merge heads (B 軸付き)
// HAVE_CUDA 未定義時は [SKIP] で return 0。
//
// 閾値: 純コピー・変換・gather は bit 一致 (memcmp 相当)。timestep は double 参照に対する相対誤差
//       (sigma ~0.1 の sin 成分 ~1e-5 でも相対で合うこと = FP16 サブノーマル回避の根拠)。
// 入力: FP16 変換と add には massive 相当 (6e4) を含める。
#include <cstring>
#include <iostream>
#include <vector>

#ifdef HAVE_CUDA
#include "kernels/dit_misc.cuh"
#include "kernels/elementwise.cuh"
#include "tests/dit_test_util.cuh"
#endif

namespace dollama
{

#ifdef HAVE_CUDA

static bool same_bits(const char* name, const std::vector<__half>& a, const std::vector<__half>& b)
{
    if (a.size() != b.size())
    {
        std::cerr << "[" << name << "] size mismatch\n";
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i)
    {
        if (dtu::half_bits(a[i]) != dtu::half_bits(b[i]))
        {
            std::cerr << "[" << name << "] bit mismatch at " << i << ": " << __half2float(a[i]) << " vs "
                      << __half2float(b[i]) << "\n";
            return false;
        }
    }
    std::cout << "[" << name << "] PASSED (bit-exact)\n";
    return true;
}

// ---------------- FP16 -> FP32 ----------------
static bool test_f16_to_f32()
{
    const size_t n = (1u << 20) + 3; // 非 256 倍数
    std::vector<float> src = dtu::randn(n, 1, 100.0f);
    src[0] = 65504.0f;
    src[1] = -65504.0f;
    src[2] = 6.0e-8f; // サブノーマル
    src[3] = 0.0f;
    const std::vector<__half> h = dtu::encode_half(src);

    __half* d_in  = dtu::upload(h);
    float*  d_out = dtu::alloc_dev<float>(n);
    launch_f16_to_f32(d_in, d_out, static_cast<long long>(n));
    const std::vector<float> got = dtu::download(d_out, n);
    dtu::free_dev(d_in);
    dtu::free_dev(d_out);

    for (size_t i = 0; i < n; ++i)
    {
        const float ref = __half2float(h[i]);
        if (std::memcmp(&ref, &got[i], sizeof(float)) != 0)
        {
            std::cerr << "[f16_to_f32] mismatch at " << i << "\n";
            return false;
        }
    }
    std::cout << "[f16_to_f32] PASSED (bit-exact)\n";
    return true;
}

// ---------------- plain add (既存 launch_add) ----------------
static bool test_plain_add()
{
    const size_t n = 2u * 4096 * 1024 + 5;
    std::vector<float> a = dtu::randn(n, 2, 100.0f);
    std::vector<float> b = dtu::randn(n, 3, 100.0f);
    a[7] = 6.0e4f;
    b[7] = 4.0e3f;
    const std::vector<__half> ah = dtu::encode_half(a);
    const std::vector<__half> bh = dtu::encode_half(b);

    std::vector<__half> ref(n);
    for (size_t i = 0; i < n; ++i)
    {
        ref[i] = __float2half(__half2float(ah[i]) + __half2float(bh[i]));
    }

    __half* d_a   = dtu::upload(ah);
    __half* d_b   = dtu::upload(bh);
    __half* d_out = dtu::alloc_dev<__half>(n);
    launch_add(d_a, d_b, d_out, static_cast<int>(n));
    const std::vector<__half> got = dtu::download(d_out, n);
    launch_add(d_a, d_b, d_a, static_cast<int>(n)); // in-place
    const std::vector<__half> got_ip = dtu::download(d_a, n);
    dtu::free_dev(d_a);
    dtu::free_dev(d_b);
    dtu::free_dev(d_out);

    return same_bits("plain_add out-of-place", got, ref) && same_bits("plain_add in-place", got_ip, ref);
}

// ---------------- embedding gather ----------------
static bool run_gather(const char* name, bool with_scale)
{
    const int B = 2, n_tokens = 37, out_len = 512, dim = 1024, vocab = 1000;
    const std::vector<__half> table = dtu::encode_half(dtu::randn(static_cast<size_t>(vocab) * dim, 4, 3.0f));

    std::vector<int64_t> ids(static_cast<size_t>(B) * n_tokens);
    std::mt19937 rng(5);
    for (auto& v : ids)
    {
        v = static_cast<int64_t>(rng() % vocab);
    }
    ids[3]              = -1;     // 範囲外 → 0 行
    ids[n_tokens + 5]   = vocab;  // 範囲外 → 0 行
    ids[n_tokens + 6]   = vocab - 1;
    const std::vector<float> rs = dtu::randn(ids.size(), 6, 0.3f, 1.0f);

    std::vector<__half> ref(static_cast<size_t>(B) * out_len * dim, __float2half(0.0f));
    for (int b = 0; b < B; ++b)
    {
        for (int t = 0; t < n_tokens; ++t)
        {
            const size_t k  = static_cast<size_t>(b) * n_tokens + t;
            const int64_t id = ids[k];
            if (id < 0 || id >= vocab)
            {
                continue;
            }
            for (int d = 0; d < dim; ++d)
            {
                float v = __half2float(table[static_cast<size_t>(id) * dim + d]);
                if (with_scale)
                {
                    v *= rs[k];
                }
                ref[(static_cast<size_t>(b) * out_len + t) * dim + d] = __float2half(v);
            }
        }
    }

    __half*  d_table = dtu::upload(table);
    int64_t* d_ids   = dtu::upload(ids);
    float*   d_rs    = with_scale ? dtu::upload(rs) : nullptr;
    __half*  d_out   = dtu::alloc_dev<__half>(ref.size());
    CUDA_CHECK(cudaMemset(d_out, 0xFF, ref.size() * sizeof(__half))); // 未書込を検出するため NaN で埋める
    launch_embedding_gather_f16(d_table, d_ids, d_rs, d_out, B, n_tokens, out_len, dim, vocab);
    const std::vector<__half> got = dtu::download(d_out, ref.size());
    dtu::free_dev(d_table);
    dtu::free_dev(d_ids);
    if (d_rs != nullptr)
    {
        dtu::free_dev(d_rs);
    }
    dtu::free_dev(d_out);
    return same_bits(name, got, ref);
}

static bool test_embedding_gather()
{
    return run_gather("embedding_gather with row_scale (T5 weights) + pad512", true)
        && run_gather("embedding_gather no scale + pad512", false);
}

// ---------------- timestep embedding FP32 ----------------
static bool run_timestep(const char* name, const std::vector<float>& ts, int dim, double abs_scale)
{
    const int B = static_cast<int>(ts.size());
    const int half = dim / 2;
    std::vector<double> ref(static_cast<size_t>(B) * dim), allow(static_cast<size_t>(B) * dim);
    for (int b = 0; b < B; ++b)
    {
        for (int i = 0; i < half; ++i)
        {
            const double freq = std::exp(-std::log(10000.0) * i / half);
            const double arg  = static_cast<double>(ts[b]) * freq;
            const double c = std::cos(arg);
            const double s = std::sin(arg);
            const size_t o = static_cast<size_t>(b) * dim;
            ref[o + i]        = c;
            ref[o + half + i] = s;
            const double abs_term = abs_scale * (1.0 + std::fabs(arg));
            allow[o + i]        = 5e-6 * std::fabs(c) + abs_term;
            // 小さい arg の sin は相対で合わせる (FP16 ならサブノーマル域に落ちる値)
            allow[o + half + i] = 5e-6 * std::fabs(s) + ((std::fabs(arg) < 0.5) ? 1e-12 : abs_term);
        }
    }

    float* d_out = dtu::alloc_dev<float>(ref.size());
    bool ok = true;
    if (B == 1)
    {
        launch_timestep_embedding_f32(d_out, ts[0], dim, 10000.0f);
    }
    else
    {
        float* d_t = dtu::upload(ts);
        launch_timestep_embedding_f32_batched(d_out, d_t, B, dim, 10000.0f);
        dtu::free_dev(d_t);
    }
    const std::vector<float> got = dtu::download(d_out, ref.size());
    dtu::free_dev(d_out);
    ok = dtu::check_f32_out(name, got, ref, allow, 1.0);
    return ok;
}

static bool test_timestep_f32()
{
    bool ok = true;
    ok = run_timestep("timestep_f32 scalar sigma=0.0955 dim2048", {0.0955f}, 2048, 1e-6) && ok;
    ok = run_timestep("timestep_f32 batched sigma {0.0955,0.5,1.0} dim2048", {0.0955f, 0.5f, 1.0f}, 2048, 1e-6) && ok;
    ok = run_timestep("timestep_f32 scalar t=999 dim320 (SDXL-like)", {999.0f}, 320, 1e-6) && ok;
    return ok;
}

// ---------------- split / merge heads ----------------
static std::vector<__half> cpu_split(const std::vector<__half>& in, int B, int T, int H, int Dh)
{
    std::vector<__half> out(in.size());
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < Dh; ++d)
                {
                    out[((static_cast<size_t>(b) * H + h) * T + t) * Dh + d] =
                        in[(static_cast<size_t>(b) * T + t) * H * Dh + h * Dh + d];
                }
    return out;
}

// 参照用: src/infer/unet.cu の static k_split_heads / k_merge_heads (B 軸なし) の複製。
// unet.cu 側は static でリンクできないため、テスト内に同一コードを置いて B=1 の bit 一致を確認する。
// unet.cu 側を変更したらここも追従させること (純コピーなので値は変わらないはず)。
static __global__ void legacy_split_heads_kernel(const __half* in, __half* out, int tokens, int heads, int Dh)
{
    const long total = (long)tokens * heads * Dh;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long)gridDim.x * blockDim.x)
    {
        const int d = (int)(idx % Dh);
        long t1 = idx / Dh;
        const int h = (int)(t1 % heads);
        const int t = (int)(t1 / heads);
        out[((long)h * tokens + t) * Dh + d] = in[(long)t * heads * Dh + h * Dh + d];
    }
}

static __global__ void legacy_merge_heads_kernel(const __half* in, __half* out, int tokens, int heads, int Dh)
{
    const long total = (long)tokens * heads * Dh;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long)gridDim.x * blockDim.x)
    {
        const int d = (int)(idx % Dh);
        long t1 = idx / Dh;
        const int h = (int)(t1 % heads);
        const int t = (int)(t1 / heads);
        out[(long)t * heads * Dh + h * Dh + d] = in[((long)h * tokens + t) * Dh + d];
    }
}

static void legacy_split_heads(const __half* d_in, __half* d_out, int tokens, int heads, int Dh)
{
    const long total = (long)tokens * heads * Dh;
    long bl = (total + 255) / 256;
    const int blocks = (int)(bl < 65535 ? bl : 65535);
    legacy_split_heads_kernel<<<blocks, 256>>>(d_in, d_out, tokens, heads, Dh);
    CUDA_CHECK_KERNEL();
}

static void legacy_merge_heads(const __half* d_in, __half* d_out, int tokens, int heads, int Dh)
{
    const long total = (long)tokens * heads * Dh;
    long bl = (total + 255) / 256;
    const int blocks = (int)(bl < 65535 ? bl : 65535);
    legacy_merge_heads_kernel<<<blocks, 256>>>(d_in, d_out, tokens, heads, Dh);
    CUDA_CHECK_KERNEL();
}

static bool run_heads(const char* name, int B, int T, int H, int Dh)
{
    const size_t n = static_cast<size_t>(B) * T * H * Dh;
    const std::vector<__half> in = dtu::encode_half(dtu::randn(n, 7, 10.0f));
    const std::vector<__half> ref_split = cpu_split(in, B, T, H, Dh);

    __half* d_in    = dtu::upload(in);
    __half* d_split = dtu::alloc_dev<__half>(n);
    __half* d_back  = dtu::alloc_dev<__half>(n);
    launch_split_heads_b(d_in, d_split, B, T, H, Dh);
    launch_merge_heads_b(d_split, d_back, B, T, H, Dh);
    const std::vector<__half> got_split = dtu::download(d_split, n);
    const std::vector<__half> got_back  = dtu::download(d_back, n);
    bool ok = same_bits((std::string(name) + " split").c_str(), got_split, ref_split)
           && same_bits((std::string(name) + " merge(split)=id").c_str(), got_back, in);

    if (B == 1)
    {
        // 複製元 (unet.cu の static 版を本ファイル内に複製した legacy_*) と bit 一致
        __half* d_old = dtu::alloc_dev<__half>(n);
        legacy_split_heads(d_in, d_old, T, H, Dh);
        ok = same_bits((std::string(name) + " split vs legacy").c_str(), dtu::download(d_old, n), got_split) && ok;
        legacy_merge_heads(d_split, d_old, T, H, Dh);
        ok = same_bits((std::string(name) + " merge vs legacy").c_str(), dtu::download(d_old, n), got_back) && ok;
        dtu::free_dev(d_old);
    }
    dtu::free_dev(d_in);
    dtu::free_dev(d_split);
    dtu::free_dev(d_back);
    return ok;
}

static bool test_heads()
{
    bool ok = true;
    ok = run_heads("heads B2 T512 H16 Dh128", 2, 512, 16, 128) && ok;
    ok = run_heads("heads B2 T512 H16 Dh64", 2, 512, 16, 64) && ok;
    ok = run_heads("heads B1 T4096 H16 Dh128", 1, 4096, 16, 128) && ok;
    ok = run_heads("heads B1 T7 H3 Dh5 (odd)", 1, 7, 3, 5) && ok;
    return ok;
}

static void bench_misc()
{
    const int B = 2, T = 4096, H = 16, Dh = 128;
    const size_t n = static_cast<size_t>(B) * T * H * Dh;
    const std::vector<__half> in = dtu::encode_half(dtu::randn(n, 8, 1.0f));
    __half* d_in  = dtu::upload(in);
    __half* d_out = dtu::alloc_dev<__half>(n);
    float*  d_f32 = dtu::alloc_dev<float>(n);

    float ms = dtu::bench_median_ms([&]()
    {
        launch_split_heads_b(d_in, d_out, B, T, H, Dh);
    });
    std::cout << "[bench_dit_misc] split_heads B2 T4096 H16 Dh128 median=" << ms << " ms BW="
              << 2.0 * n * sizeof(__half) / (ms * 1e-3) / 1e9 << " GB/s (N=20)\n";
    ms = dtu::bench_median_ms([&]()
    {
        launch_merge_heads_b(d_in, d_out, B, T, H, Dh);
    });
    std::cout << "[bench_dit_misc] merge_heads B2 T4096 H16 Dh128 median=" << ms << " ms BW="
              << 2.0 * n * sizeof(__half) / (ms * 1e-3) / 1e9 << " GB/s (N=20)\n";
    ms = dtu::bench_median_ms([&]()
    {
        launch_f16_to_f32(d_in, d_f32, static_cast<long long>(n));
    });
    std::cout << "[bench_dit_misc] f16_to_f32 n=" << n << " median=" << ms << " ms BW="
              << static_cast<double>(n) * (sizeof(__half) + sizeof(float)) / (ms * 1e-3) / 1e9 << " GB/s (N=20)\n";
    dtu::free_dev(d_in);
    dtu::free_dev(d_out);
    dtu::free_dev(d_f32);
}

#endif // HAVE_CUDA

} // namespace dollama

int main()
{
#ifndef HAVE_CUDA
    std::cout << "[test_dit_misc] [SKIP] HAVE_CUDA undefined\n";
    return 0;
#else
    bool ok = true;
    ok = dollama::test_f16_to_f32() && ok;
    ok = dollama::test_plain_add() && ok;
    ok = dollama::test_embedding_gather() && ok;
    ok = dollama::test_timestep_f32() && ok;
    ok = dollama::test_heads() && ok;
    if (!ok)
    {
        std::cerr << "[test_dit_misc] FAILED\n";
        return 1;
    }
    dollama::bench_misc();
    std::cout << "[test_dit_misc] ALL PASSED\n";
    return 0;
#endif
}
