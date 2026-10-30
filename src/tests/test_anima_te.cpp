// Anima A1: Qwen3 TE グルー (anima_text_tokenizer.hpp / qwen3_encoder.hpp) のテスト。
//
//   T1 純関数 (どこでも): make_qwen_padded / append_t5_eos
//   T2 token 一致: golden の pos/neg prompt で Qwen・T5 id 列が golden と完全一致 + t5_weights が全て 1
//   T3 hidden 一致 (CPU f32): golden te_last_hidden との rel_max (token0 と他を分離) <= 2e-4
//   T4 hidden 一致 (NPU):     非 token0 <= 2e-2・token0 <= 5e-2
//   T5 計測 (ゲートにしない): NPU / CPU encode 中央値 (N=20)
//
// 閾値は暫定: A1 の Python 実測 (CPU 7.22e-5 / NPU 1.11e-2・token0 2.6e-2) の約 2 倍。
// ゲートの意味は「A1 の Python 経路と同じ結果を C++ で再現できた」。
// rel_max の定義は scripts/dollma_convert_anima_text_encoder.py compare_hidden と同じ:
//   token 別 rel = max_d |ref-got| / max_d |ref| (token0 = 行 0・rest = 行 1..n-1 の最大)。
//
// SKIP 規約: OV 無し・モデル無し・NPU 無しは [SKIP] (exit 0)。
//   DOLLAMA_ANIMA_GOLDEN 未設定は golden 系 (T2〜T4) のみ SKIP。設定済みで読めない・形状が想定外は FAIL。
//   T3/T4 は encoder を単離するため golden の Qwen id を使う (tokenizer DLL 不要)。T2 のみ tokenizer DLL 必須。
#include "infer/anima_text_tokenizer.hpp"
#include "infer/qwen3_encoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef ANIMA_TE_XML
#define ANIMA_TE_XML ""
#endif
#ifndef ANIMA_TOK_QWEN_XML
#define ANIMA_TOK_QWEN_XML ""
#endif
#ifndef ANIMA_TOK_T5_XML
#define ANIMA_TOK_T5_XML ""
#endif
#ifndef TOKENIZERS_DLL
#define TOKENIZERS_DLL ""
#endif

using namespace dollama;

namespace
{

int g_fail = 0;

void check(bool cond, const std::string& msg)
{
    if (!cond)
    {
        std::cerr << "[test_anima_te] FAIL: " << msg << "\n";
        ++g_fail;
    }
}

bool file_exists(const std::string& p)
{
    // MinGW libstdc++ は open 失敗でも good() が true になる実装があるため is_open() で判定する
    std::ifstream f(p, std::ios::binary);
    return !p.empty() && f.is_open();
}

// ---- T1 純関数 ----
void test_pure()
{
    // 通常: 右 pad・mask 1/0・n
    {
        const QwenTokens t = make_qwen_padded({10, 20, 30}, 8);
        check(t.n == 3, "T1 n==3");
        check(t.ids.size() == 8 && t.mask.size() == 8, "T1 長さ L");
        check(t.ids[0] == 10 && t.ids[1] == 20 && t.ids[2] == 30, "T1 先頭は raw id");
        bool pad_ok = true, mask_ok = true;
        for (int i = 0; i < 8; ++i)
        {
            if (i >= 3 && t.ids[i] != 151643)
            {
                pad_ok = false;
            }
            if (t.mask[i] != (i < 3 ? 1 : 0))
            {
                mask_ok = false;
            }
        }
        check(pad_ok, "T1 pad id = 151643");
        check(mask_ok, "T1 mask 1/0");
    }
    // ちょうど L
    {
        const QwenTokens t = make_qwen_padded({1, 2, 3, 4}, 4);
        check(t.n == 4 && t.mask[3] == 1, "T1 n==L");
    }
    // 空 → pad 1 個・mask=1・n=1
    {
        const QwenTokens t = make_qwen_padded({}, 8);
        check(t.n == 1 && t.ids[0] == 151643 && t.mask[0] == 1 && t.mask[1] == 0, "T1 空 prompt = pad 1 個 mask=1 n=1");
        check(t.ids.size() == 8, "T1 空でも長さ L");
    }
    // n > L は例外
    {
        bool thrown = false;
        try
        {
            make_qwen_padded({1, 2, 3, 4, 5}, 4);
        }
        catch (const std::length_error&)
        {
            thrown = true;
        }
        check(thrown, "T1 n>L は length_error");
    }
    // 既定 L = 128
    {
        const QwenTokens t = make_qwen_padded({7});
        check(t.ids.size() == 128 && t.mask.size() == 128, "T1 既定 L=128");
    }
    // T5 eos
    {
        const auto a = append_t5_eos({5, 6});
        check(a.size() == 3 && a[2] == 1, "T1 T5 末尾に eos=1");
        const auto b = append_t5_eos({5, 1});
        check(b.size() == 2 && b[1] == 1, "T1 T5 既に eos なら重複しない");
        const auto c = append_t5_eos({});
        check(c.size() == 1 && c[0] == 1, "T1 T5 空は [eos]");
    }
    std::cout << "[T1] pure functions done\n";
}

#ifdef HAVE_OPENVINO

// ---- safetensors 部分読み (test_anima_rope.cpp の方式を F32 / I64 へ一般化) ----
struct Tensor
{
    std::string            dtype;
    std::vector<long long> shape;
    std::vector<char>      bytes;
    size_t                 numel() const
    {
        size_t n = 1;
        for (long long s : shape)
        {
            n *= static_cast<size_t>(s);
        }
        return n;
    }
};

bool read_tensor(const std::string& path, const std::string& key, const std::string& want_dtype, Tensor& out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
    {
        return false;
    }
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 8);
    if (!f || n == 0 || n > (1ull << 31))
    {
        return false;
    }
    std::string hdr(static_cast<size_t>(n), '\0');
    f.read(&hdr[0], static_cast<std::streamsize>(n));
    if (!f)
    {
        return false;
    }
    const std::string needle = "\"" + key + "\":{";
    const size_t      kp     = hdr.find(needle);
    if (kp == std::string::npos)
    {
        return false;
    }
    const size_t ob = hdr.find('{', kp);
    const size_t oe = hdr.find('}', ob);
    if (ob == std::string::npos || oe == std::string::npos)
    {
        return false;
    }
    const std::string obj = hdr.substr(ob, oe - ob + 1);
    if (obj.find("\"" + want_dtype + "\"") == std::string::npos)
    {
        return false;
    }
    auto parse_list = [&](const char* name) -> std::vector<long long>
    {
        std::vector<long long> v;
        const size_t           p = obj.find(name);
        if (p == std::string::npos)
        {
            return v;
        }
        size_t       i = obj.find('[', p) + 1;
        const size_t e = obj.find(']', i);
        while (i < e)
        {
            while (i < e && (obj[i] == ' ' || obj[i] == ','))
            {
                ++i;
            }
            if (i >= e)
            {
                break;
            }
            char* endp = nullptr;
            v.push_back(std::strtoll(obj.c_str() + i, &endp, 10));
            i = static_cast<size_t>(endp - obj.c_str());
        }
        return v;
    };
    out.dtype                        = want_dtype;
    out.shape                        = parse_list("\"shape\"");
    const std::vector<long long> off = parse_list("\"data_offsets\"");
    if (off.size() != 2 || off[1] <= off[0])
    {
        return false;
    }
    const size_t bytes = static_cast<size_t>(off[1] - off[0]);
    out.bytes.resize(bytes);
    f.seekg(static_cast<std::streamoff>(8 + n + static_cast<uint64_t>(off[0])));
    f.read(out.bytes.data(), static_cast<std::streamsize>(bytes));
    return static_cast<bool>(f);
}

std::vector<int64_t> as_i64(const Tensor& t)
{
    std::vector<int64_t> v(t.bytes.size() / 8);
    std::copy(t.bytes.begin(), t.bytes.end(), reinterpret_cast<char*>(v.data()));
    return v;
}

std::vector<float> as_f32(const Tensor& t)
{
    std::vector<float> v(t.bytes.size() / 4);
    std::copy(t.bytes.begin(), t.bytes.end(), reinterpret_cast<char*>(v.data()));
    return v;
}

// golden 1 側 (pos または neg) の読み込み結果
struct GoldenSide
{
    std::string          prompt;
    std::vector<int64_t> qwen_ids;
    std::vector<int64_t> t5_ids;
    std::vector<float>   t5_weights;
    std::vector<float>   hidden;  // [n,1024] (n = qwen_ids.size())
};

// golden 出典: docs/logs/anima-a0/anima_golden_meta.json l.2-3 (prompt_id p2・anima-base-v1.0)
const char* const kPosPrompt =
    "masterpiece, best quality, score_7, safe, 1girl, solo, upper body, holding cup, both hands, smile, short brown "
    "hair, casual clothes, simple background, white background";
const char* const kNegPrompt =
    "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic "
    "aberration, multiple views, multiple girls";

// 形状が想定外・読めなければ false (呼び出し側で FAIL)。
bool load_side(const std::string& path, const std::string& side, const char* prompt, GoldenSide& g)
{
    Tensor q, t5, w, h;
    if (!read_tensor(path, side + "_qwen_ids_i64", "I64", q) || !read_tensor(path, side + "_t5_ids_i64", "I64", t5) ||
        !read_tensor(path, side + "_t5_weights_f32", "F32", w) ||
        !read_tensor(path, side + "_te_last_hidden_f32", "F32", h))
    {
        std::cerr << "[test_anima_te] cannot read golden keys for " << side << " from " << path << "\n";
        return false;
    }
    g.prompt     = prompt;
    g.qwen_ids   = as_i64(q);
    g.t5_ids     = as_i64(t5);
    g.t5_weights = as_f32(w);
    std::vector<float> hid = as_f32(h);
    const size_t       n   = g.qwen_ids.size();
    // 想定: [1,n,1024] or [n,1024] (有効行のみ)。[1,128,1024] の場合は先頭 n 行に切る。
    if (n == 0 || n > 128 || h.shape.empty() || h.shape.back() != 1024)
    {
        std::cerr << "[test_anima_te] unexpected golden shape (" << side << " hidden / qwen ids)\n";
        return false;
    }
    if (hid.size() == n * 1024)
    {
        g.hidden = std::move(hid);
    }
    else if (hid.size() == 128u * 1024u)
    {
        g.hidden.assign(hid.begin(), hid.begin() + static_cast<std::ptrdiff_t>(n * 1024));
    }
    else
    {
        std::cerr << "[test_anima_te] unexpected golden hidden element count " << hid.size() << " (n=" << n << ")\n";
        return false;
    }
    return true;
}

struct Rel
{
    double token0 = 0.0;
    double rest   = 0.0;
    double overall = 0.0;  // max|d| / max|ref| (参考)
    bool   finite = true;
};

// compare_hidden と同じ定義 (ref/got: [n,1024] f32)。
Rel compare_hidden(const std::vector<float>& ref, const std::vector<float>& got, int n)
{
    Rel    r;
    double dmax = 0.0, rmax = 0.0;
    for (int t = 0; t < n; ++t)
    {
        double tok_d = 0.0, tok_r = 0.0;
        for (int k = 0; k < 1024; ++k)
        {
            const double a = ref[static_cast<size_t>(t) * 1024 + k];
            const double b = got[static_cast<size_t>(t) * 1024 + k];
            if (!std::isfinite(b))
            {
                r.finite = false;
            }
            tok_d = std::max(tok_d, std::fabs(a - b));
            tok_r = std::max(tok_r, std::fabs(a));
        }
        const double rel = tok_d / std::max(tok_r, 1e-30);
        if (t == 0)
        {
            r.token0 = rel;
        }
        else
        {
            r.rest = std::max(r.rest, rel);
        }
        dmax = std::max(dmax, tok_d);
        rmax = std::max(rmax, tok_r);
    }
    r.overall = dmax / (rmax > 0.0 ? rmax : 1.0);
    return r;
}

bool has_device(const std::string& name)
{
    ov::Core core;
    for (const std::string& d : core.get_available_devices())
    {
        if (d == name || d.rfind(name + ".", 0) == 0)
        {
            return true;
        }
    }
    return false;
}

double median_ms(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

void bench(AnimaQwen3Encoder& enc, const QwenTokens& tk, const std::string& label)
{
    enc.encode(tk);  // warmup
    std::vector<double> ms;
    for (int i = 0; i < 20; ++i)
    {
        const auto t0 = std::chrono::steady_clock::now();
        enc.encode(tk);
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::cout << "[T5] " << label << " encode median (N=20, n=" << tk.n << ") = " << median_ms(ms)
              << " ms (参考値・ゲートにしない)\n";
}

void test_hidden(const std::string& golden_path, const GoldenSide& pos, const GoldenSide& neg)
{
    const std::string xml = ANIMA_TE_XML;
    if (!file_exists(xml))
    {
        std::cout << "[T3-T5] [SKIP] TE IR not found: " << xml << "\n";
        return;
    }
    struct Dev
    {
        const char* name;
        double      tol_rest;
        double      tol_tok0;
        const char* tag;
    };
    const Dev devs[] = {{"CPU", 2e-4, 2e-4, "T3"}, {"NPU", 2e-2, 5e-2, "T4"}};
    for (const Dev& d : devs)
    {
        if (std::string(d.name) == "NPU" && !has_device("NPU"))
        {
            std::cout << "[" << d.tag << "] [SKIP] NPU device not available\n";
            continue;
        }
        try
        {
            AnimaQwen3Encoder enc(xml, d.name);
            for (const GoldenSide* g : {&pos, &neg})
            {
                const QwenTokens tk  = make_qwen_padded(g->qwen_ids);
                const auto       out = enc.encode(tk);
                check(out.size() == static_cast<size_t>(tk.n) * 1024, std::string(d.tag) + " encode 出力 [n,1024]");
                const Rel r = compare_hidden(g->hidden, out, tk.n);
                const char* side = (g == &pos) ? "pos" : "neg";
                std::cout << "[" << d.tag << "] " << d.name << " " << side << " n=" << tk.n << " token0_rel=" << r.token0
                          << " rest_rel=" << r.rest << " rel_max(overall)=" << r.overall << "\n";
                check(r.finite, std::string(d.tag) + " non-finite output");
                check(r.rest <= d.tol_rest, std::string(d.tag) + " " + side + " rest rel " + std::to_string(r.rest) +
                                                " > " + std::to_string(d.tol_rest));
                check(r.token0 <= d.tol_tok0, std::string(d.tag) + " " + side + " token0 rel " +
                                                  std::to_string(r.token0) + " > " + std::to_string(d.tol_tok0));
            }
            bench(enc, make_qwen_padded(pos.qwen_ids), d.name);
        }
        catch (const std::exception& e)
        {
            check(false, std::string(d.tag) + " " + d.name + " exception: " + e.what());
        }
    }
    (void)golden_path;
}

void test_tokens(const GoldenSide& pos, const GoldenSide& neg)
{
    const std::string qxml = ANIMA_TOK_QWEN_XML, txml = ANIMA_TOK_T5_XML, dll = TOKENIZERS_DLL;
    if (!file_exists(qxml) || !file_exists(txml) || !file_exists(dll))
    {
        std::cout << "[T2] [SKIP] tokenizer IR / openvino_tokenizers DLL not found (dll='" << dll << "')\n";
        return;
    }
    try
    {
        AnimaTextTokenizer tok(qxml, txml, dll);
        for (const GoldenSide* g : {&pos, &neg})
        {
            const char* side = (g == &pos) ? "pos" : "neg";
            const auto  q    = tok.tokenize_qwen(g->prompt);
            const std::vector<int64_t> q_raw(q.ids.begin(), q.ids.begin() + q.n);
            check(q_raw == g->qwen_ids, std::string("T2 ") + side + " Qwen ids != golden (n=" + std::to_string(q.n) +
                                            " golden=" + std::to_string(g->qwen_ids.size()) + ")");
            const auto t5 = tok.tokenize_t5(g->prompt);
            check(t5 == g->t5_ids, std::string("T2 ") + side + " T5 ids != golden (n=" + std::to_string(t5.size()) +
                                       " golden=" + std::to_string(g->t5_ids.size()) + ")");
            std::cout << "[T2] " << side << " qwen n=" << q.n << " t5 n=" << t5.size() << "\n";
        }
    }
    catch (const std::exception& e)
    {
        check(false, std::string("T2 exception: ") + e.what());
    }
}

void test_golden_dependent()
{
    const char* env = std::getenv("DOLLAMA_ANIMA_GOLDEN");
    if (!env || !*env)
    {
        std::cout << "[T2-T5] [SKIP] DOLLAMA_ANIMA_GOLDEN unset (golden 系は研究機)\n";
        return;
    }
    GoldenSide pos, neg;
    if (!load_side(env, "pos", kPosPrompt, pos) || !load_side(env, "neg", kNegPrompt, neg))
    {
        // 設定されているのに読めない / 形状が想定外は FAIL
        check(false, std::string("cannot load golden (pos/neg) from ") + env);
        return;
    }
    // t5_weights は全て 1 前提 (違えば重み付け対応が要る = 止めて報告)
    for (const GoldenSide* g : {&pos, &neg})
    {
        bool all_one = !g->t5_weights.empty();
        for (float w : g->t5_weights)
        {
            if (w != 1.0f)
            {
                all_one = false;
            }
        }
        check(all_one, "t5_weights がすべて 1 ではない (重み付け記法の対応が必要)");
        check(g->t5_ids.size() >= 1 && g->t5_weights.size() == g->t5_ids.size(),
              "t5_weights の要素数が t5_ids と一致しない");
    }
    std::cout << "[golden] loaded pos qwen n=" << pos.qwen_ids.size() << " t5 n=" << pos.t5_ids.size()
              << " / neg qwen n=" << neg.qwen_ids.size() << " t5 n=" << neg.t5_ids.size() << "\n";
    test_tokens(pos, neg);
    test_hidden(env, pos, neg);
}

#endif // HAVE_OPENVINO

} // namespace

int main()
{
    test_pure();
#ifdef HAVE_OPENVINO
    test_golden_dependent();
#else
    {
        // OV 無しビルドでも golden 指定の誤りは検出する (設定済みで読めなければ FAIL)
        const char* env = std::getenv("DOLLAMA_ANIMA_GOLDEN");
        if (env && *env && !file_exists(env))
        {
            check(false, std::string("cannot read golden: ") + env);
        }
        std::cout << "[T2-T5] [SKIP] built without OpenVINO\n";
    }
#endif
    if (g_fail != 0)
    {
        std::cerr << "[test_anima_te] FAILED (" << g_fail << ")\n";
        return 1;
    }
    std::cout << "[test_anima_te] ALL PASSED\n";
    return 0;
}
