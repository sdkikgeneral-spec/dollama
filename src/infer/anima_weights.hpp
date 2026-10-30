#pragma once
// Anima DiT (Cosmos-Predict2 2B + llm_adapter) の BF16 safetensors をデバイスへ載せる (Anima A2-P K5 デバイス部)。
//
// - ホスト側の変換ロジックは src/io/bf16.hpp (bf16_to_f32 / f32_to_f16_rne)、
//   名前表と経路分類は src/models/anima_dit_names.hpp (anima_dit_path) に寄せてある。本ファイルは転送だけ。
// - 経路: 変調系 (AdaLN Linear 1/2・final_layer.adaln_modulation.{1,2}・t_embedder.1.linear_{1,2}・t_embedding_norm.weight)
//         = FP32 (bf16 -> f32 は厳密)。
//         それ以外 (GEMM 行き・qk-norm・各 norm・embed 等) = FP16 (bf16 -> f32 -> f16 RNE)。
// - 通常の C++ ヘッダ (cuda_runtime.h / cuda_fp16.h のみ)。.cpp (C++20) からビルドする: 名前表が C++17 機能を使い、
//   .cu は /std:c++14 固定のため (カーネル無し・ホスト API のみなので nvcc は不要)。
// - DeviceWeights / unet.cu は触らない (既存出荷経路と独立)。
//
// VRAM 見積り (685 件・概算。実測は test_anima_weights の RESULT 行 f16_bytes / f32_bytes を正とする):
//   FP16 経路は 2 byte/要素 = 元の BF16 と同サイズ。FP32 経路 (変調系: DiT 28 block x 3 x
//   (2048x256 + 256x6144) 約 0.18B 要素 + final / time 分) だけ 4 byte/要素 (BF16 比 +2 byte)。
//   合計 ~ (BF16 テンソル総量 ~4.2GB) + (変調系の追加分 ~0.4GB) = 概ね 4.5〜5GB。
//   (hidden 2048・adaLN LoRA rank 256・linear_2 出力 3x2048 = 6144 は docs/anima-plan.md の構造記述で確認済み。
//    変調系の件数は名前表で確定: FP32 173 / FP16 512 = 計 685。t_embedding_norm.weight は FP32 経路 (2048 要素・無視できる量))
// ホスト側の一時: SafeTensors がファイル全体 (~4.2GB) を読み込むため、ロード中のホスト RAM は
//   +4.2GB と tensor 1 本分の変換バッファ。load() 戻りで SafeTensors は破棄される。

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace dollama
{

// デバイス上の 1 テンソル (所有しない view。寿命は AnimaWeights が持つ)。
struct AnimaDevTensor
{
    const void*         ptr   = nullptr;  // cudaMalloc 領域 (F16 経路なら __half / F32 経路なら float)
    size_t              numel = 0;
    std::vector<size_t> shape;
};

class AnimaWeights
{
public:
    AnimaWeights() = default;
    ~AnimaWeights();
    AnimaWeights(const AnimaWeights&)            = delete;
    AnimaWeights& operator=(const AnimaWeights&) = delete;
    AnimaWeights(AnimaWeights&& o) noexcept;
    AnimaWeights& operator=(AnimaWeights&& o) noexcept;

    // BF16 safetensors (anima-base-v1.0.safetensors 等) を読み、名前表の 685 件を経路どおりに載せる。
    // 表の名前が無い・dtype が BF16 でない・shape とバイト数が合わない場合は std::runtime_error
    // (載せた分は破棄される)。表に無い余分なキーは無視して extra_keys() に数だけ残す。
    // 名前は "net." 付き (on-disk) / 無し (内部名) のどちらで引いても同じ。
    static AnimaWeights load(const std::string& safetensors_path);

    // FP16 経路の重み。名前が表に無い・経路が FP32 の場合は std::runtime_error。
    const __half* get_f16(const std::string& name) const;
    // FP32 経路 (変調系) の重み。名前が表に無い・経路が FP16 の場合は std::runtime_error。
    const float* get_f32(const std::string& name) const;

    // numel / shape 付きで引く。その経路に無ければ nullptr。
    const AnimaDevTensor* find_f16(const std::string& name) const;
    const AnimaDevTensor* find_f32(const std::string& name) const;

    size_t count_f16() const { return f16_.size(); }
    size_t count_f32() const { return f32_.size(); }
    size_t bytes_f16() const { return bytes_f16_; }
    size_t bytes_f32() const { return bytes_f32_; }
    size_t total_bytes() const { return bytes_f16_ + bytes_f32_; }
    size_t extra_keys() const { return extra_keys_; }

    // 全 cudaFree。以後 get_* は throw する。
    void release();

private:
    // キーは内部名 ("net." 無し)。
    std::map<std::string, AnimaDevTensor> f16_;
    std::map<std::string, AnimaDevTensor> f32_;
    size_t                                bytes_f16_  = 0;
    size_t                                bytes_f32_  = 0;
    size_t                                extra_keys_ = 0;
};

}  // namespace dollama
