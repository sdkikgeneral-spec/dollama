// Anima DiT 重みローダ (デバイス部)。詳細は anima_weights.hpp。
// 変換は io/bf16.hpp・経路分類は models/anima_dit_names.hpp。ここは転送だけ。
#include "infer/anima_weights.hpp"

#include "io/bf16.hpp"
#include "io/safetensors.hpp"
#include "models/anima_dit_names.hpp"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace dollama
{

namespace
{

// kernels/utils.cuh の CUDA_CHECK 相当 (.cpp から .cuh を引かない)
#define ANIMA_CUDA_CHECK(call)                                                                          do                                                                                                  {                                                                                                       cudaError_t err_ = (call);                                                                          if (err_ != cudaSuccess)                                                                            {                                                                                                       throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err_));              }                                                                                               } while (0)

}  // namespace

AnimaWeights::~AnimaWeights()
{
    release();
}

AnimaWeights::AnimaWeights(AnimaWeights&& o) noexcept
    : f16_(std::move(o.f16_)),
      f32_(std::move(o.f32_)),
      bytes_f16_(o.bytes_f16_),
      bytes_f32_(o.bytes_f32_),
      extra_keys_(o.extra_keys_)
{
    o.f16_.clear();
    o.f32_.clear();
    o.bytes_f16_  = 0;
    o.bytes_f32_  = 0;
    o.extra_keys_ = 0;
}

AnimaWeights& AnimaWeights::operator=(AnimaWeights&& o) noexcept
{
    if (this != &o)
    {
        release();
        f16_        = std::move(o.f16_);
        f32_        = std::move(o.f32_);
        bytes_f16_  = o.bytes_f16_;
        bytes_f32_  = o.bytes_f32_;
        extra_keys_ = o.extra_keys_;
        o.f16_.clear();
        o.f32_.clear();
        o.bytes_f16_  = 0;
        o.bytes_f32_  = 0;
        o.extra_keys_ = 0;
    }
    return *this;
}

void AnimaWeights::release()
{
    for (auto& kv : f16_)
    {
        cudaFree(const_cast<void*>(kv.second.ptr));
    }
    for (auto& kv : f32_)
    {
        cudaFree(const_cast<void*>(kv.second.ptr));
    }
    f16_.clear();
    f32_.clear();
    bytes_f16_ = 0;
    bytes_f32_ = 0;
}

AnimaWeights AnimaWeights::load(const std::string& safetensors_path)
{
    SafeTensors  st(safetensors_path);
    AnimaWeights w;  // 例外時はデストラクタが載せた分を解放する

    const std::vector<std::string> names = anima_dit_ondisk_names();
    for (const std::string& ondisk : names)
    {
        if (!st.contains(ondisk))
        {
            throw std::runtime_error("AnimaWeights: tensor missing in safetensors: " + ondisk);
        }
        if (st.dtype(ondisk) != StDtype::BF16)
        {
            throw std::runtime_error(std::string("AnimaWeights: dtype is not BF16: ") + ondisk + " (" +
                                     st_dtype_name(st.dtype(ondisk)) + ")");
        }
        size_t         nbytes = 0;
        const uint8_t* raw    = st.tensor_bytes(ondisk, nbytes);
        size_t         numel  = 1;
        for (size_t d : st.shape(ondisk))
        {
            numel *= d;
        }
        if (numel * 2 != nbytes)
        {
            throw std::runtime_error("AnimaWeights: shape and byte size mismatch: " + ondisk);
        }
        const auto path = anima_dit_path(ondisk);
        if (!path)
        {
            throw std::runtime_error("AnimaWeights: no path for " + ondisk);
        }

        // raw は 2 byte 境界でない可能性があるので memcpy で読む
        std::vector<uint16_t> bf(numel);
        std::memcpy(bf.data(), raw, nbytes);

        AnimaDevTensor t;
        t.numel = numel;
        t.shape = st.shape(ondisk);
        void* dev = nullptr;
        if (*path == AnimaWeightPath::F32)
        {
            std::vector<float> h(numel);
            for (size_t i = 0; i < numel; ++i)
            {
                h[i] = bf16_to_f32(bf[i]);
            }
            // 先に map へ登録 (ptr = nullptr) してから確保する: 挿入失敗で確保済みが漏れず、確保失敗でも free(nullptr) で安全
            AnimaDevTensor& slot = w.f32_[anima_dit_internal_name(ondisk)];
            slot                 = t;
            ANIMA_CUDA_CHECK(cudaMalloc(&dev, numel * sizeof(float)));
            slot.ptr = dev;
            w.bytes_f32_ += numel * sizeof(float);
            ANIMA_CUDA_CHECK(cudaMemcpy(dev, h.data(), numel * sizeof(float), cudaMemcpyHostToDevice));
        }
        else
        {
            std::vector<uint16_t> h(numel);
            for (size_t i = 0; i < numel; ++i)
            {
                h[i] = f32_to_f16_rne(bf16_to_f32(bf[i]));
            }
            // 先に map へ登録 (ptr = nullptr) してから確保する: 挿入失敗で確保済みが漏れず、確保失敗でも free(nullptr) で安全
            AnimaDevTensor& slot = w.f16_[anima_dit_internal_name(ondisk)];
            slot                 = t;
            ANIMA_CUDA_CHECK(cudaMalloc(&dev, numel * sizeof(uint16_t)));
            slot.ptr = dev;
            w.bytes_f16_ += numel * sizeof(uint16_t);
            ANIMA_CUDA_CHECK(cudaMemcpy(dev, h.data(), numel * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
    }
    const size_t loaded = w.f16_.size() + w.f32_.size();
    const size_t total  = st.names().size();
    w.extra_keys_       = total > loaded ? total - loaded : 0;
    return w;
}

const AnimaDevTensor* AnimaWeights::find_f16(const std::string& name) const
{
    auto it = f16_.find(anima_dit_internal_name(name));
    return it == f16_.end() ? nullptr : &it->second;
}

const AnimaDevTensor* AnimaWeights::find_f32(const std::string& name) const
{
    auto it = f32_.find(anima_dit_internal_name(name));
    return it == f32_.end() ? nullptr : &it->second;
}

const __half* AnimaWeights::get_f16(const std::string& name) const
{
    const AnimaDevTensor* t = find_f16(name);
    if (!t)
    {
        throw std::runtime_error("AnimaWeights::get_f16: not an FP16-path tensor (or unknown): " + name);
    }
    return static_cast<const __half*>(t->ptr);
}

const float* AnimaWeights::get_f32(const std::string& name) const
{
    const AnimaDevTensor* t = find_f32(name);
    if (!t)
    {
        throw std::runtime_error("AnimaWeights::get_f32: not an FP32-path tensor (or unknown): " + name);
    }
    return static_cast<const float*>(t->ptr);
}

}  // namespace dollama
