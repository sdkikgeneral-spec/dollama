#pragma once

// Anima 用 text tokenizer (Qwen3 / T5)。
//
// A1 で変換した OV tokenizer IR (models/anima-tokenizers/{qwen,t5}/openvino_tokenizer.xml) を
// openvino_tokenizers 拡張 DLL 経由で読む。pad / mask / 空 prompt / eos の処理は
// モデル無しでテストできるよう純関数 (make_qwen_padded / append_t5_eos) に分ける。
//
// 規則の出典: scripts/dollma_convert_anima_text_encoder.py
//   - Qwen: 特殊 token なし・右 pad (pad id 151643)・静的 [1,L]。空 prompt は OV tokenizer が n=0 を返すので
//           pad 1 個 (mask=1・n=1) に置換 (pipeline_qwen_ids / EMPTY_PROMPT_RULE)。
//   - T5:   可変長・pad なし。末尾が eos(=1) でなければ C++ 側で足す。空は [eos] 1 個
//           (pipeline_t5_ids / EMPTY_PROMPT_RULE)。重み付け記法 (T5 weights) は範囲外 (全 1 前提)。

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef HAVE_OPENVINO
#include <openvino/openvino.hpp>
#endif

namespace dollama
{

constexpr int64_t kAnimaQwenPadId = 151643;
constexpr int64_t kAnimaT5EosId   = 1;
constexpr int     kAnimaQwenSeqLen = 128;

// Qwen3 TE 入力 (静的 [1,L] の 1 行分)。ids / mask は長さ L・有効 token は先頭 n 個。
struct QwenTokens
{
    std::vector<int64_t> ids;
    std::vector<int64_t> mask;
    int                  n = 0;
};

// raw_ids (特殊 token なし) を右 pad して長さ L の ids / mask にする。
//   - 空 (n=0) は pad 1 個・mask=1・n=1 に置換 (Python の pipeline_qwen_ids と同じ)。
//   - n > L は std::length_error (黙って切り詰めない。超過時の扱いは A5 の未決事項)。
inline QwenTokens make_qwen_padded(const std::vector<int64_t>& raw_ids, int L = kAnimaQwenSeqLen)
{
    if (L <= 0)
    {
        throw std::invalid_argument("make_qwen_padded: L must be positive");
    }
    if (raw_ids.size() > static_cast<size_t>(L))
    {
        throw std::length_error("make_qwen_padded: token 数 " + std::to_string(raw_ids.size()) +
                                " が L=" + std::to_string(L) + " を超えています");
    }
    QwenTokens t;
    t.ids.assign(static_cast<size_t>(L), kAnimaQwenPadId);
    t.mask.assign(static_cast<size_t>(L), 0);
    if (raw_ids.empty())
    {
        t.mask[0] = 1;
        t.n       = 1;
        return t;
    }
    for (size_t i = 0; i < raw_ids.size(); ++i)
    {
        t.ids[i]  = raw_ids[i];
        t.mask[i] = 1;
    }
    t.n = static_cast<int>(raw_ids.size());
    return t;
}

// OV tokenizer の Qwen 出力 (ids, mask: 長さ L) → QwenTokens。検証付きの純関数。
//   - mask は先頭から連続する 1 のあとに 0 だけが続くこと・ids[n:] は pad であること (違えば runtime_error)。
//   - n >= L は length_error (IR が max_length で打ち切るため n==L は切り詰めと区別できない)。
//   - n == 0 (空 prompt) は make_qwen_padded が pad 1 個 (mask=1) へ置換する。
inline QwenTokens qwen_tokens_from_ov(const std::vector<int64_t>& ids, const std::vector<int64_t>& mask)
{
    if (ids.size() != mask.size() || ids.empty())
    {
        throw std::runtime_error("qwen_tokens_from_ov: ids / mask の長さが不正です");
    }
    const size_t L = ids.size();
    size_t       n = 0;
    while (n < L && mask[n] == 1)
    {
        ++n;
    }
    for (size_t i = n; i < L; ++i)
    {
        if (mask[i] != 0)
        {
            throw std::runtime_error("qwen_tokens_from_ov: mask が先頭連続の 1 + 0 ではありません (index " +
                                     std::to_string(i) + ")");
        }
        if (ids[i] != kAnimaQwenPadId)
        {
            throw std::runtime_error("qwen_tokens_from_ov: ids[n:] が pad ではありません (index " +
                                     std::to_string(i) + ")");
        }
    }
    if (n >= L)
    {
        throw std::length_error("qwen_tokens_from_ov: token 数が L=" + std::to_string(L) +
                                " 以上 (超過または切り詰めの疑い)");
    }
    return make_qwen_padded(std::vector<int64_t>(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(n)),
                            static_cast<int>(L));
}

// T5 ids の末尾に eos=1 を付ける。既に末尾が eos なら足さない (pipeline_t5_ids と同じ)。空は [eos]。
inline std::vector<int64_t> append_t5_eos(std::vector<int64_t> ids)
{
    if (ids.empty() || ids.back() != kAnimaT5EosId)
    {
        ids.push_back(kAnimaT5EosId);
    }
    return ids;
}

// T5 入力 (可変長・pad なし)。weights は現状すべて 1.0 (重み付け記法は未対応)。
struct T5Tokens
{
    std::vector<int64_t> ids;
    std::vector<float>   weights;
};

constexpr size_t kAnimaT5MaxLen = 512;

// raw T5 ids → eos 付き ids + 全 1.0 の weights。長さ > 512 は length_error。
inline T5Tokens make_t5_tokens(std::vector<int64_t> raw_ids)
{
    T5Tokens t;
    t.ids = append_t5_eos(std::move(raw_ids));
    if (t.ids.size() > kAnimaT5MaxLen)
    {
        throw std::length_error("make_t5_tokens: T5 長 " + std::to_string(t.ids.size()) + " > " +
                                std::to_string(kAnimaT5MaxLen));
    }
    t.weights.assign(t.ids.size(), 1.0f);
    return t;
}

#ifdef HAVE_OPENVINO

// OV tokenizer IR を読む tokenizer (CPU 固定: 軽量)。DLL 登録は read_model 前に必須。
class AnimaTextTokenizer
{
public:
    AnimaTextTokenizer(const std::string& qwen_xml, const std::string& t5_xml, const std::string& tokenizers_dll,
                       int qwen_len = kAnimaQwenSeqLen)
        : qwen_len_(qwen_len)
    {
        core_.add_extension(tokenizers_dll);
        qwen_req_ = core_.compile_model(core_.read_model(qwen_xml), "CPU").create_infer_request();
        t5_req_   = core_.compile_model(core_.read_model(t5_xml), "CPU").create_infer_request();
        // IR の静的 L と構築引数 qwen_len が一致することを空 prompt で確認する (不一致は構築時に例外)。
        ov::Tensor in(ov::element::string, {1});
        in.data<std::string>()[0] = "";
        qwen_req_.set_input_tensor(in);
        qwen_req_.infer();
        if (qwen_req_.get_tensor("input_ids").get_size() != static_cast<size_t>(qwen_len_))
        {
            throw std::runtime_error("AnimaTextTokenizer: tokenizer IR の L が qwen_len=" + std::to_string(qwen_len_) +
                                     " と一致しません");
        }
    }

    int qwen_len() const { return qwen_len_; }

    // prompt → 右 pad 済み Qwen 入力 (検証は qwen_tokens_from_ov)。
    QwenTokens tokenize_qwen(const std::string& prompt)
    {
        ov::Tensor in(ov::element::string, {1});
        in.data<std::string>()[0] = prompt;
        qwen_req_.set_input_tensor(in);
        qwen_req_.infer();
        const ov::Tensor ids  = qwen_req_.get_tensor("input_ids");
        const ov::Tensor mask = qwen_req_.get_tensor("attention_mask");
        if (ids.get_size() != static_cast<size_t>(qwen_len_) || mask.get_size() != static_cast<size_t>(qwen_len_))
        {
            throw std::runtime_error("tokenize_qwen: 出力長が L=" + std::to_string(qwen_len_) + " ではありません");
        }
        const int64_t* ip = ids.data<int64_t>();
        const int64_t* mp = mask.data<int64_t>();
        return qwen_tokens_from_ov(std::vector<int64_t>(ip, ip + qwen_len_), std::vector<int64_t>(mp, mp + qwen_len_));
    }

    // prompt → T5 ids (末尾 eos 付き) + weights (現状すべて 1.0)。長さ > 512 は length_error。
    T5Tokens tokenize_t5(const std::string& prompt)
    {
        ov::Tensor in(ov::element::string, {1});
        in.data<std::string>()[0] = prompt;
        t5_req_.set_input_tensor(in);
        t5_req_.infer();
        const ov::Tensor ids = t5_req_.get_tensor("input_ids");
        const int64_t*   p   = ids.data<int64_t>();
        return make_t5_tokens(std::vector<int64_t>(p, p + ids.get_size()));
    }

private:
    ov::Core         core_;
    ov::InferRequest qwen_req_;
    ov::InferRequest t5_req_;
    int              qwen_len_;
};

#endif // HAVE_OPENVINO

} // namespace dollama
