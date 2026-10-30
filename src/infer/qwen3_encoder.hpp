#pragma once

// Anima Qwen3 0.6B text encoder の OpenVINO ラッパー (A1 のグルー)。
//
// IR (models/anima-text-encoder/model_ov.xml・FP16):
//   入力 "input_ids" / "attention_mask" ともに i64 [1,128] 静的
//   出力 0 "last_hidden_state" f32 [1,128,1024] (1 本のみ)
// 有効なのは先頭 n 行。pad 行は捨てる (encode は [n,1024] を返す)。
//
// 型厳守: 入力は i64 (i32 を渡すと NPU が領域外読み出しで 0xC0000409)。
// CPU は FP16 IR を f32 推論させる (INFERENCE_PRECISION_HINT=f32・A1 の基準値と条件を揃える)。
// NPU 失敗時の CPU 退避はここに入れない (呼び出し側 = A5 の backend 構築の責務・CLIP と同じ)。

#ifdef HAVE_OPENVINO

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <openvino/openvino.hpp>

#include "infer/anima_text_tokenizer.hpp"

namespace dollama
{

class AnimaQwen3Encoder
{
public:
    static constexpr int HIDDEN = 1024;

    AnimaQwen3Encoder(const std::string& model_xml, const std::string& device) : device_(device)
    {
        auto ov_model = core_.read_model(model_xml);
        ov::AnyMap props;
        if (device == "CPU")
        {
            props[ov::hint::inference_precision.name()] = ov::element::f32;
        }
        compiled_ = core_.compile_model(ov_model, device, props);
        request_  = compiled_.create_infer_request();

        // 入出力の shape / element_type を IR から読んで検証 (L は IR 由来。A5 で L=64 にしても API 不変)。
        const auto in_ids  = compiled_.input("input_ids");
        const auto in_mask = compiled_.input("attention_mask");
        if (in_ids.get_element_type() != ov::element::i64 || in_mask.get_element_type() != ov::element::i64)
        {
            throw std::runtime_error("AnimaQwen3Encoder: 入力 element_type が i64 ではありません");
        }
        const ov::PartialShape ps = in_ids.get_partial_shape();
        if (ps.is_dynamic() || ps.size() != 2 || ps[0].get_length() != 1 || in_mask.get_shape() != in_ids.get_shape())
        {
            throw std::runtime_error("AnimaQwen3Encoder: 入力が静的 [1,L] ではありません");
        }
        seq_len_ = static_cast<int>(ps[1].get_length());
        const ov::Shape os = compiled_.output(0).get_shape();
        if (os.size() != 3 || os[0] != 1 || static_cast<int>(os[1]) != seq_len_ || os[2] != static_cast<size_t>(HIDDEN))
        {
            throw std::runtime_error("AnimaQwen3Encoder: 出力が [1,L,1024] ではありません");
        }
    }

    int seq_len() const { return seq_len_; }

    const std::string& device() const { return device_; }

    // tokens → [n,1024] f32 (行優先・n = tokens.n)。ids / mask は長さ seq_len_ であること。
    std::vector<float> encode(const QwenTokens& tokens)
    {
        if (tokens.ids.size() != static_cast<size_t>(seq_len_) || tokens.mask.size() != static_cast<size_t>(seq_len_) ||
            tokens.n < 1 || tokens.n > seq_len_)
        {
            throw std::invalid_argument("AnimaQwen3Encoder::encode: tokens の形状が不正です");
        }
        ov::Tensor ids(ov::element::i64, {1, static_cast<size_t>(seq_len_)});
        ov::Tensor mask(ov::element::i64, {1, static_cast<size_t>(seq_len_)});
        int64_t*   ip = ids.data<int64_t>();
        int64_t*   mp = mask.data<int64_t>();
        for (int i = 0; i < seq_len_; ++i)
        {
            ip[i] = tokens.ids[static_cast<size_t>(i)];
            mp[i] = tokens.mask[static_cast<size_t>(i)];
        }
        request_.set_tensor("input_ids", ids);
        request_.set_tensor("attention_mask", mask);
        request_.infer();

        const ov::Tensor out = request_.get_output_tensor(0);
        const size_t     want = static_cast<size_t>(seq_len_) * HIDDEN;
        if (out.get_size() != want)
        {
            throw std::runtime_error("AnimaQwen3Encoder::encode: 出力要素数が [1,128,1024] ではありません");
        }
        const float* p = out.data<float>();
        return std::vector<float>(p, p + static_cast<size_t>(tokens.n) * HIDDEN);
    }

private:
    ov::Core          core_;
    ov::CompiledModel compiled_;
    ov::InferRequest  request_;
    std::string       device_;
    int               seq_len_ = 0;
};

} // namespace dollama

#endif // HAVE_OPENVINO
