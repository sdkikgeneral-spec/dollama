// AnimaWeights (BF16 safetensors -> デバイス FP16 / FP32) テスト (Anima A2-P K5 デバイス部)。
//
// 実重み: 環境変数 DOLLAMA_ANIMA_WEIGHTS = anima-base-v1.0.safetensors のパス。
//   未設定 -> SKIP (exit 0)。設定済みで読めない / 検査不一致 -> FAIL。
// 検査:
//   1. 685 件が名前表の経路どおりに載った (件数は名前表から数える (現行 FP32 = 173 / FP16 = 512)・片方の経路にだけ存在)
//   2. デバイスから戻した値が T2a の変換関数 (bf16_to_f32 / f32_to_f16_rne) の結果と bit 一致 (全要素)
//   3. 経路違いの get_*・未知名は例外。内部名 / on-disk 名のどちらでも同じポインタ
//   4. numel / shape が safetensors と一致
//   5. 確保量 (cudaMemGetInfo の差) が total_bytes 以上・概ね一致し、release で戻る
// 実行時は "[test_anima_weights] RESULT ..." 行を必ず出す。
#include "infer/anima_weights.hpp"

#include "io/bf16.hpp"
#include "io/safetensors.hpp"
#include "models/anima_dit_names.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <iostream>
#include <string>
#include <vector>

using namespace dollama;

namespace
{

#define CUDA_OK(call)                                                                                  do                                                                                                 {                                                                                                      cudaError_t e_ = (call);                                                                           if (e_ != cudaSuccess)                                                                             {                                                                                                      throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_));                }                                                                                              } while (0)

int g_fail = 0;

void check(bool cond, const std::string& msg)
{
    if (!cond)
    {
        std::cerr << "[test_anima_weights] FAIL: " << msg << "\n";
        ++g_fail;
    }
}

template <typename F>
bool throws(F f)
{
    try
    {
        f();
    }
    catch (const std::exception&)
    {
        return true;
    }
    return false;
}

size_t free_bytes()
{
    size_t f = 0, t = 0;
    CUDA_OK(cudaMemGetInfo(&f, &t));
    return f;
}

}  // namespace

int main()
{
    const char* env = std::getenv("DOLLAMA_ANIMA_WEIGHTS");
    if (!env || !*env)
    {
        std::cout << "[test_anima_weights] RESULT SKIP (DOLLAMA_ANIMA_WEIGHTS not set; device weights unchecked)\n";
        return 0;
    }

    try
    {
        int ndev = 0;
        CUDA_OK(cudaGetDeviceCount(&ndev));
        check(ndev > 0, "no CUDA device");
        CUDA_OK(cudaFree(0));  // コンテキスト確立 (以降の free 差分に初期化分を含めない)

        SafeTensors  st(env);  // 比較用のホスト側参照
        const size_t free_before = free_bytes();
        AnimaWeights w           = AnimaWeights::load(env);
        const size_t free_after  = free_bytes();

        const std::vector<std::string> names = anima_dit_ondisk_names();
        size_t n32 = 0, n16 = 0, bad_value = 0, bad_shape = 0, elems = 0;
        for (const std::string& n : names)
        {
            const auto path = anima_dit_path(n);
            check(path.has_value(), "no path: " + n);
            if (!path)
            {
                continue;
            }
            const std::string     internal = anima_dit_internal_name(n);
            const bool            is32     = (*path == AnimaWeightPath::F32);
            const AnimaDevTensor* t16      = w.find_f16(n);
            const AnimaDevTensor* t32      = w.find_f32(n);
            check((t16 != nullptr) == !is32 && (t32 != nullptr) == is32, "path mismatch: " + n);
            const AnimaDevTensor* t = is32 ? t32 : t16;
            if (!t)
            {
                continue;
            }
            check(is32 ? (w.get_f32(n) == w.get_f32(internal)) : (w.get_f16(n) == w.get_f16(internal)),
                  "name alias mismatch: " + n);

            size_t         nbytes = 0;
            const uint8_t* raw    = st.tensor_bytes(n, nbytes);
            const size_t   numel  = nbytes / 2;
            if (t->numel != numel || t->shape != st.shape(n))
            {
                ++bad_shape;
                check(false, "numel/shape mismatch: " + n);
                continue;
            }
            elems += numel;
            std::vector<uint16_t> bf(numel);
            std::memcpy(bf.data(), raw, nbytes);

            if (is32)
            {
                ++n32;
                std::vector<float> back(numel);
                CUDA_OK(cudaMemcpy(back.data(), t->ptr, numel * sizeof(float), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < numel; ++i)
                {
                    const float ref = bf16_to_f32(bf[i]);
                    if (std::memcmp(&ref, &back[i], sizeof(float)) != 0)
                    {
                        ++bad_value;
                    }
                }
            }
            else
            {
                ++n16;
                std::vector<uint16_t> back(numel);
                CUDA_OK(cudaMemcpy(back.data(), t->ptr, numel * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < numel; ++i)
                {
                    if (back[i] != f32_to_f16_rne(bf16_to_f32(bf[i])))
                    {
                        ++bad_value;
                    }
                }
            }
        }
        check(n32 + n16 == kAnimaWeightCount, "loaded count " + std::to_string(n32 + n16));
        // 期待件数は名前表 (anima_dit_ondisk_names + anima_dit_path) から数える (定数の二重管理をしない)
        size_t exp32 = 0, exp16 = 0;
        for (const std::string& n : names)
        {
            const auto p = anima_dit_path(n);
            (p && *p == AnimaWeightPath::F32 ? exp32 : exp16)++;
        }
        check(n32 == exp32 && n16 == exp16, "path counts f32=" + std::to_string(n32) + " f16=" + std::to_string(n16) +
                                                " expected f32=" + std::to_string(exp32) + " f16=" + std::to_string(exp16));
        check(w.count_f32() == n32 && w.count_f16() == n16, "count accessors");
        check(bad_value == 0, "bit mismatch elements: " + std::to_string(bad_value));

        // 例外系
        const std::string f32name = "net.blocks.0.adaln_modulation_self_attn.1.weight";
        const std::string f16name = "net.blocks.0.self_attn.q_proj.weight";
        check(throws([&] { w.get_f16(f32name); }), "get_f16 on FP32-path name must throw");
        check(throws([&] { w.get_f32(f16name); }), "get_f32 on FP16-path name must throw");
        check(throws([&] { w.get_f16("net.blocks.99.self_attn.q_proj.weight"); }), "unknown name must throw");
        check(w.find_f16("nonexistent") == nullptr, "find_f16 unknown must be null");

        // VRAM: 実確保量は total_bytes 以上・cudaMalloc の粒度 / コンテキスト増分として +256MB 以内
        const size_t total = w.total_bytes();
        const size_t f16b  = w.bytes_f16();
        const size_t f32b  = w.bytes_f32();
        const size_t extra = w.extra_keys();
        const long long used_s = static_cast<long long>(free_before) - static_cast<long long>(free_after);  // 符号付き (ラップ防止)
        const size_t    used   = used_s > 0 ? static_cast<size_t>(used_s) : 0;
        check(used >= total, "VRAM delta smaller than total_bytes");
        check(used <= total + (256u << 20), "VRAM delta far above total_bytes");
        w.release();
        const size_t free_rel = free_bytes();
        check(free_rel + (64u << 20) >= free_before, "release did not return VRAM");
        check(throws([&] { w.get_f16(f16name); }), "get after release must throw");

        std::printf("[test_anima_weights] RESULT %s: tensors=%zu (f32=%zu f16=%zu) elems=%zu bit_mismatch=%zu "
                    "shape_mismatch=%zu f16_bytes=%.1fMB f32_bytes=%.1fMB total=%.1fMB vram_delta=%.1fMB "
                    "extra_keys=%zu\n",
                    g_fail ? "FAIL" : "PASS", n32 + n16, n32, n16, elems, bad_value, bad_shape, f16b / 1048576.0,
                    f32b / 1048576.0, total / 1048576.0, used / 1048576.0, extra);
    }
    catch (const std::exception& e)
    {
        std::cerr << "[test_anima_weights] FAIL: DOLLAMA_ANIMA_WEIGHTS set but load failed: " << env << " (" << e.what() << ")\n";
        std::cout << "[test_anima_weights] RESULT FAIL (load or CUDA error)\n";
        return 1;
    }
    return g_fail ? 1 : 0;
}
