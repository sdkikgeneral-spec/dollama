// anima_dit_names.hpp (Cosmos on-disk 名 <-> 内部名 <-> diffusers 名・FP32 / FP16 経路分類) 単体テスト (Anima A2-P K5)。
//
// 検査:
//   1. 名前表 685 件・重複なし・内部名との往復
//   2. P2 名対応表 JSON (docs/logs/anima-a2/prep/p2/anima_name_map.json) の 685 キー集合と一致・diffusers 名も全件一致
//   3. 経路分類の本数 (名前ベース): FP32 経路 = 28*6 + 2 + 2 + 1 = 173 本 / FP16 経路 = 512 本
//   4. 未知名・不正 block 番号は nullopt
// JSON が読めなければ FAIL (SKIP にしない)。実行時は "[test_anima_dit_names] RESULT ..." 行を出す。
#include "models/anima_dit_names.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <set>
#include <string>

#ifndef ANIMA_NAME_MAP_JSON
#error "ANIMA_NAME_MAP_JSON が未定義"
#endif

using namespace dollama;

namespace
{

int g_fail = 0;

void check(bool cond, const std::string& msg)
{
    if (!cond)
    {
        std::cerr << "[test_anima_dit_names] FAIL: " << msg << "\n";
        ++g_fail;
    }
}

}  // namespace

int main()
{
    const std::vector<std::string> names = anima_dit_ondisk_names();
    const std::set<std::string>    uniq(names.begin(), names.end());
    check(names.size() == kAnimaWeightCount, "名前表の件数 " + std::to_string(names.size()));
    check(uniq.size() == names.size(), "名前表に重複");

    // 往復
    for (const auto& n : names)
    {
        check(anima_dit_ondisk_name(anima_dit_internal_name(n)) == n, "往復不一致: " + n);
        check(anima_dit_internal_name(n).rfind("net.", 0) != 0, "内部名に net. が残る: " + n);
        check(anima_dit_kind(n).has_value() && anima_dit_kind(anima_dit_internal_name(n)) == anima_dit_kind(n),
              "kind が引けない / 内部名で結果が違う: " + n);
    }

    // P2 JSON との突合
    size_t json_n  = 0;
    size_t diff_ok = 0;
    {
        std::ifstream f(ANIMA_NAME_MAP_JSON);
        if (!f)
        {
            check(false, std::string("P2 JSON が読めない: ") + ANIMA_NAME_MAP_JSON);
        }
        else
        {
            try
            {
            const nlohmann::json j = nlohmann::json::parse(f);
            const auto&          m = j.at("map");
            json_n                 = m.size();
            check(json_n == kAnimaWeightCount, "P2 JSON の件数 " + std::to_string(json_n));
            for (auto it = m.begin(); it != m.end(); ++it)
            {
                if (!uniq.count(it.key()))
                {
                    check(false, "JSON にあって名前表に無い: " + it.key());
                    continue;
                }
                const auto        d   = anima_dit_diffusers_name(it.key());
                const std::string exp = it.value().at("diffusers").get<std::string>();
                if (d && *d == exp)
                {
                    ++diff_ok;
                }
                else
                {
                    check(false, "diffusers 名不一致: " + it.key() + " (表 " + (d ? *d : "<none>") + " / JSON " + exp + ")");
                }
            }
            for (const auto& n : names)
            {
                check(m.contains(n), "名前表にあって JSON に無い: " + n);
            }
            }
            catch (const std::exception& e)
            {
                check(false, std::string("P2 JSON が不正: ") + e.what());
            }
        }
    }

    // 経路分類の本数 (名前ベース)
    size_t n32 = 0;
    size_t n16 = 0;
    for (const auto& n : names)
    {
        const auto p = anima_dit_path(n);
        check(p.has_value(), "経路が引けない: " + n);
        if (p)
        {
            (*p == AnimaWeightPath::F32 ? n32 : n16)++;
        }
    }
    check(n32 == 28 * 6 + 2 + 2 + 1, "FP32 経路の本数 " + std::to_string(n32) + " (期待 173)");
    check(n16 == kAnimaWeightCount - 173, "FP16 経路の本数 " + std::to_string(n16) + " (期待 512)");
    check(anima_dit_path("net.final_layer.linear.weight") == AnimaWeightPath::F16, "final_layer.linear は FP16");
    check(anima_dit_path("net.final_layer.adaln_modulation.2.weight") == AnimaWeightPath::F32, "final_layer adaLN は FP32");
    check(anima_dit_path("net.blocks.3.self_attn.q_norm.weight") == AnimaWeightPath::F16, "qk-norm は FP16");
    check(anima_dit_path("net.t_embedder.1.linear_1.weight") == AnimaWeightPath::F32, "time_embed linear は FP32");
    check(anima_dit_path("net.t_embedding_norm.weight") == AnimaWeightPath::F32, "t_embedding_norm は FP32 (timestep / 変調経路)");

    // 未知名
    for (const char* bad : {"net.blocks.28.self_attn.q_proj.weight", "net.blocks.0.self_attn.q_proj.bias",
                            "net.blocks.00.mlp.layer1.weight", "net.blocks..mlp.layer1.weight",
                            "net.llm_adapter.blocks.6.norm_mlp.weight", "net.foo", "", "net.",
                            "blocks.0.mlp.layer3.weight"})
    {
        check(!anima_dit_kind(bad).has_value() && !anima_dit_path(bad).has_value() &&
                  !anima_dit_diffusers_name(bad).has_value(),
              std::string("未知名が受理された: ") + bad);
    }
    // 内部名 (net. 無し) は引ける
    check(anima_dit_kind("blocks.27.mlp.layer2.weight") == AnimaWeightKind::DitLinearMlp, "内部名で kind が引ける");

    std::cout << "[test_anima_dit_names] RESULT " << (g_fail ? "FAIL" : "PASS") << " names=" << names.size()
              << " json=" << json_n << " diffusers_match=" << diff_ok << " fp32=" << n32 << " fp16=" << n16
              << " (fail=" << g_fail << ")\n";
    return g_fail ? 1 : 0;
}
