#pragma once
// Anima (Cosmos-Predict2 2B DiT + llm_adapter) の重み名表と FP32 / FP16 経路の分類 (ヘッダオンリー・純 C++)。
// Anima A2-P K5。分類の正本はこのファイル 1 か所 (P4 の往復集合 ② との突き合わせ元)。
//
// 名前:
//   on-disk 名 = safetensors のキー ("net." 接頭辞付き・685 件)。
//   内部名     = on-disk 名から "net." を除いたもの (blocks.N.… / llm_adapter.… / final_layer.… 等)。
//   diffusers 名 = P2 名対応表 (docs/logs/anima-a2/prep/p2/anima_name_map.json) 側の名前 (突合用)。
// 構成: DiT 28 block x 20 + llm_adapter 6 block x 19 + 単独 11 = 685。
//
// 経路 (docs/anima-plan.md §5.3 K5 / A2-0 の読み直し):
//   FP32 経路 = timestep / 変調経路 (§5 l.227・§6 l.626-629): blocks の adaln_modulation_{self_attn,cross_attn,mlp}.{1,2}・
//               final_layer.adaln_modulation.{1,2}・t_embedder.1.linear_{1,2}・t_embedding_norm (AdaLN の入力側 RMSNorm)
//               = 173 本。A2-0 の cast 0 化 1,847 件が属す側 (t_embedding_norm は cast 系が全 0 なので件数に寄与しない)。
//   FP16 経路 = それ以外全部 (GEMM 行き + qk-norm 重み + adapter の norm・embed 等) = 512 本。qk-norm は FP16 (計画どおり。
//               `_wf32` 案は未決のため分類を変えない)。cast 0 化 6,098 件が属す側。
//   経路の公開入口は名前経由の anima_dit_path のみ (種別 → 経路は anima_names_detail 内)。

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dollama
{

constexpr int    kAnimaDitBlocks     = 28;
constexpr int    kAnimaAdapterBlocks = 6;
constexpr size_t kAnimaWeightCount   = 685;

// 重みの種別 (A2-0 の classify_tensor の分類と同名・`other` は持たない = 未知名は nullopt)。
enum class AnimaWeightKind
{
    AdalnLinear1,
    AdalnLinear2,
    FinalLayer,
    QkNormWeight,
    TimeEmbedNorm,
    TimeEmbedLinear,
    PatchEmbed,
    AdapterEmbed,
    AdapterNormWeight,
    AdapterLinear,
    DitLinearAttn,
    DitLinearMlp,
};

enum class AnimaWeightPath
{
    F32,
    F16,
};

namespace anima_names_detail
{

struct Entry
{
    const char*     tail;       // on-disk 名の block 内 (または単独名の "net." 以降) 部分
    const char*     diffusers;  // diffusers 側の tail (block 内は "transformer_blocks.N." 以降)
    AnimaWeightKind kind;
};

// DiT block 内 20 本 (diffusers 名は core.transformer_blocks.N. の後ろ)。
inline const std::vector<Entry>& dit_block_entries()
{
    static const std::vector<Entry> v = {
        {"adaln_modulation_self_attn.1.weight", "norm1.linear_1.weight", AnimaWeightKind::AdalnLinear1},
        {"adaln_modulation_self_attn.2.weight", "norm1.linear_2.weight", AnimaWeightKind::AdalnLinear2},
        {"adaln_modulation_cross_attn.1.weight", "norm2.linear_1.weight", AnimaWeightKind::AdalnLinear1},
        {"adaln_modulation_cross_attn.2.weight", "norm2.linear_2.weight", AnimaWeightKind::AdalnLinear2},
        {"adaln_modulation_mlp.1.weight", "norm3.linear_1.weight", AnimaWeightKind::AdalnLinear1},
        {"adaln_modulation_mlp.2.weight", "norm3.linear_2.weight", AnimaWeightKind::AdalnLinear2},
        {"self_attn.q_proj.weight", "attn1.to_q.weight", AnimaWeightKind::DitLinearAttn},
        {"self_attn.k_proj.weight", "attn1.to_k.weight", AnimaWeightKind::DitLinearAttn},
        {"self_attn.v_proj.weight", "attn1.to_v.weight", AnimaWeightKind::DitLinearAttn},
        {"self_attn.output_proj.weight", "attn1.to_out.0.weight", AnimaWeightKind::DitLinearAttn},
        {"self_attn.q_norm.weight", "attn1.norm_q.weight", AnimaWeightKind::QkNormWeight},
        {"self_attn.k_norm.weight", "attn1.norm_k.weight", AnimaWeightKind::QkNormWeight},
        {"cross_attn.q_proj.weight", "attn2.to_q.weight", AnimaWeightKind::DitLinearAttn},
        {"cross_attn.k_proj.weight", "attn2.to_k.weight", AnimaWeightKind::DitLinearAttn},
        {"cross_attn.v_proj.weight", "attn2.to_v.weight", AnimaWeightKind::DitLinearAttn},
        {"cross_attn.output_proj.weight", "attn2.to_out.0.weight", AnimaWeightKind::DitLinearAttn},
        {"cross_attn.q_norm.weight", "attn2.norm_q.weight", AnimaWeightKind::QkNormWeight},
        {"cross_attn.k_norm.weight", "attn2.norm_k.weight", AnimaWeightKind::QkNormWeight},
        {"mlp.layer1.weight", "ff.net.0.proj.weight", AnimaWeightKind::DitLinearMlp},
        {"mlp.layer2.weight", "ff.net.2.weight", AnimaWeightKind::DitLinearMlp},
    };
    return v;
}

// llm_adapter block 内 19 本 (diffusers 名は llm_adapter.blocks.N. の後ろ = 同名)。
inline const std::vector<Entry>& adapter_block_entries()
{
    static const std::vector<Entry> v = {
        {"self_attn.q_proj.weight", "self_attn.q_proj.weight", AnimaWeightKind::AdapterLinear},
        {"self_attn.k_proj.weight", "self_attn.k_proj.weight", AnimaWeightKind::AdapterLinear},
        {"self_attn.v_proj.weight", "self_attn.v_proj.weight", AnimaWeightKind::AdapterLinear},
        {"self_attn.o_proj.weight", "self_attn.o_proj.weight", AnimaWeightKind::AdapterLinear},
        {"self_attn.q_norm.weight", "self_attn.q_norm.weight", AnimaWeightKind::AdapterNormWeight},
        {"self_attn.k_norm.weight", "self_attn.k_norm.weight", AnimaWeightKind::AdapterNormWeight},
        {"cross_attn.q_proj.weight", "cross_attn.q_proj.weight", AnimaWeightKind::AdapterLinear},
        {"cross_attn.k_proj.weight", "cross_attn.k_proj.weight", AnimaWeightKind::AdapterLinear},
        {"cross_attn.v_proj.weight", "cross_attn.v_proj.weight", AnimaWeightKind::AdapterLinear},
        {"cross_attn.o_proj.weight", "cross_attn.o_proj.weight", AnimaWeightKind::AdapterLinear},
        {"cross_attn.q_norm.weight", "cross_attn.q_norm.weight", AnimaWeightKind::AdapterNormWeight},
        {"cross_attn.k_norm.weight", "cross_attn.k_norm.weight", AnimaWeightKind::AdapterNormWeight},
        {"mlp.0.weight", "mlp.0.weight", AnimaWeightKind::AdapterLinear},
        {"mlp.0.bias", "mlp.0.bias", AnimaWeightKind::AdapterLinear},
        {"mlp.2.weight", "mlp.2.weight", AnimaWeightKind::AdapterLinear},
        {"mlp.2.bias", "mlp.2.bias", AnimaWeightKind::AdapterLinear},
        {"norm_self_attn.weight", "norm_self_attn.weight", AnimaWeightKind::AdapterNormWeight},
        {"norm_cross_attn.weight", "norm_cross_attn.weight", AnimaWeightKind::AdapterNormWeight},
        {"norm_mlp.weight", "norm_mlp.weight", AnimaWeightKind::AdapterNormWeight},
    };
    return v;
}

// 単独 11 本 (tail = "net." 以降の内部名・diffusers = 完全名)。
inline const std::vector<Entry>& top_entries()
{
    static const std::vector<Entry> v = {
        {"x_embedder.proj.1.weight", "core.patch_embed.proj.weight", AnimaWeightKind::PatchEmbed},
        {"t_embedder.1.linear_1.weight", "core.time_embed.t_embedder.linear_1.weight", AnimaWeightKind::TimeEmbedLinear},
        {"t_embedder.1.linear_2.weight", "core.time_embed.t_embedder.linear_2.weight", AnimaWeightKind::TimeEmbedLinear},
        {"t_embedding_norm.weight", "core.time_embed.norm.weight", AnimaWeightKind::TimeEmbedNorm},
        {"final_layer.adaln_modulation.1.weight", "core.norm_out.linear_1.weight", AnimaWeightKind::FinalLayer},
        {"final_layer.adaln_modulation.2.weight", "core.norm_out.linear_2.weight", AnimaWeightKind::FinalLayer},
        {"final_layer.linear.weight", "core.proj_out.weight", AnimaWeightKind::FinalLayer},
        {"llm_adapter.embed.weight", "llm_adapter.embed.weight", AnimaWeightKind::AdapterEmbed},
        {"llm_adapter.norm.weight", "llm_adapter.norm.weight", AnimaWeightKind::AdapterNormWeight},
        {"llm_adapter.out_proj.weight", "llm_adapter.out_proj.weight", AnimaWeightKind::AdapterLinear},
        {"llm_adapter.out_proj.bias", "llm_adapter.out_proj.bias", AnimaWeightKind::AdapterLinear},
    };
    return v;
}

// "blocks.N." / "llm_adapter.blocks.N." の N を読む。prefix 一致後に数字列 + '.' が続く形のみ受理 (先頭 0 は不可)。
inline bool parse_block_index(std::string_view s, std::string_view prefix, int max_n, int& n, std::string_view& tail)
{
    if (s.substr(0, prefix.size()) != prefix)
    {
        return false;
    }
    const size_t i = prefix.size();
    size_t       j = i;
    int          v = 0;
    while (j < s.size() && s[j] >= '0' && s[j] <= '9' && j - i < 3)
    {
        v = v * 10 + (s[j] - '0');
        ++j;
    }
    if (j == i || j >= s.size() || s[j] != '.' || (s[i] == '0' && j - i > 1) || v >= max_n)
    {
        return false;
    }
    n    = v;
    tail = s.substr(j + 1);
    return true;
}

struct Resolved
{
    const Entry* entry   = nullptr;
    int          block   = -1;     // block 外は -1
    bool         adapter = false;  // llm_adapter の block か
};

inline std::string_view strip_net(std::string_view s)
{
    constexpr std::string_view kNet = "net.";
    return s.substr(0, kNet.size()) == kNet ? s.substr(kNet.size()) : s;
}

// 内部名または on-disk 名 (どちらも可) を表引きする。未知名は entry == nullptr。
inline Resolved resolve(std::string_view name)
{
    const std::string_view s = strip_net(name);
    Resolved               r;
    int                    n = 0;
    std::string_view       tail;
    if (parse_block_index(s, "blocks.", kAnimaDitBlocks, n, tail))
    {
        for (const Entry& e : dit_block_entries())
        {
            if (tail == e.tail)
            {
                r.entry = &e;
                r.block = n;
                return r;
            }
        }
        return r;
    }
    if (parse_block_index(s, "llm_adapter.blocks.", kAnimaAdapterBlocks, n, tail))
    {
        for (const Entry& e : adapter_block_entries())
        {
            if (tail == e.tail)
            {
                r.entry   = &e;
                r.block   = n;
                r.adapter = true;
                return r;
            }
        }
        return r;
    }
    for (const Entry& e : top_entries())
    {
        if (s == e.tail)
        {
            r.entry = &e;
            return r;
        }
    }
    return r;
}

// 種別 → 経路 (内部)。FinalLayer は adaLN とリニアで分かれるため名前側 (anima_dit_path) で扱う (ここでは FP16 = final_layer.linear)。
inline AnimaWeightPath path_of_kind(AnimaWeightKind k)
{
    switch (k)
    {
    case AnimaWeightKind::AdalnLinear1:
    case AnimaWeightKind::AdalnLinear2:
    case AnimaWeightKind::TimeEmbedLinear:
    case AnimaWeightKind::TimeEmbedNorm:
        return AnimaWeightPath::F32;
    default:
        return AnimaWeightPath::F16;
    }
}

}  // namespace anima_names_detail

// 全 on-disk 名 (685 件・"net." 付き)。順序 = DiT block 0..27 (各 20) → adapter block 0..5 (各 19) → 単独 11。
inline std::vector<std::string> anima_dit_ondisk_names()
{
    std::vector<std::string> out;
    out.reserve(kAnimaWeightCount);
    for (int b = 0; b < kAnimaDitBlocks; ++b)
    {
        for (const auto& e : anima_names_detail::dit_block_entries())
        {
            out.push_back("net.blocks." + std::to_string(b) + "." + e.tail);
        }
    }
    for (int b = 0; b < kAnimaAdapterBlocks; ++b)
    {
        for (const auto& e : anima_names_detail::adapter_block_entries())
        {
            out.push_back("net.llm_adapter.blocks." + std::to_string(b) + "." + e.tail);
        }
    }
    for (const auto& e : anima_names_detail::top_entries())
    {
        out.push_back(std::string("net.") + e.tail);
    }
    return out;
}

// on-disk 名 → 内部名 ("net." を除く)。"net." が無ければそのまま。表に載るかの検査は anima_dit_kind で行う。
inline std::string anima_dit_internal_name(std::string_view ondisk)
{
    return std::string(anima_names_detail::strip_net(ondisk));
}

// 内部名 → on-disk 名 ("net." を付ける)。
inline std::string anima_dit_ondisk_name(std::string_view internal)
{
    return std::string("net.") + std::string(internal);
}

// on-disk (または内部) 名 → diffusers 名。未知名は nullopt。
inline std::optional<std::string> anima_dit_diffusers_name(std::string_view name)
{
    const auto r = anima_names_detail::resolve(name);
    if (!r.entry)
    {
        return std::nullopt;
    }
    if (r.block < 0)
    {
        return std::string(r.entry->diffusers);
    }
    if (r.adapter)
    {
        return "llm_adapter.blocks." + std::to_string(r.block) + "." + r.entry->diffusers;
    }
    return "core.transformer_blocks." + std::to_string(r.block) + "." + r.entry->diffusers;
}

// 種別。未知名は nullopt。
inline std::optional<AnimaWeightKind> anima_dit_kind(std::string_view name)
{
    const auto r = anima_names_detail::resolve(name);
    if (!r.entry)
    {
        return std::nullopt;
    }
    return r.entry->kind;
}

// 名前 → 経路 (正本・唯一の公開入口)。FP32: blocks の AdaLN Linear 1/2・final_layer.adaln_modulation.{1,2}・
// t_embedder.1.linear_{1,2}・t_embedding_norm。final_layer.linear は FP16 GEMM 行き。未知名は nullopt。
inline std::optional<AnimaWeightPath> anima_dit_path(std::string_view name)
{
    const auto k = anima_dit_kind(name);
    if (!k)
    {
        return std::nullopt;
    }
    if (*k == AnimaWeightKind::FinalLayer)
    {
        constexpr std::string_view kAdaln = "final_layer.adaln_modulation.";
        const std::string_view     s      = anima_names_detail::strip_net(name);
        return s.substr(0, kAdaln.size()) == kAdaln ? AnimaWeightPath::F32 : AnimaWeightPath::F16;
    }
    return anima_names_detail::path_of_kind(*k);
}

}  // namespace dollama
