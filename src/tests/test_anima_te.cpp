// Anima A1: Qwen3 TE グルー (anima_text_tokenizer.hpp / qwen3_encoder.hpp) のテスト。
//
//   T1 純関数 (どこでも): make_qwen_padded / qwen_tokens_from_ov / append_t5_eos / make_t5_tokens
//   T2 token 一致: golden の pos/neg prompt で Qwen・T5 id 列が golden と完全一致 + t5_weights が全て 1
//   T3 hidden 一致 (CPU f32): token0 <= 2e-5・rest <= 2e-4・cos_min >= 0.999999
//   T4 hidden 一致 (NPU):     token0 <= 5e-2・rest <= 1e-2・cos_min >= 0.9997
//   T5 計測 (ゲートにしない): NPU / CPU encode 中央値 (N=20)
//
// 比較対象 (golden) は diffusers_anima の PyTorch CUDA FP32 パイプライン出力 (A0 golden)。
// 閾値は暫定: A1 の token 別実測 (real n=41・pos 相当) に余裕を持たせた値。
//   CPU: token0 8.4e-6 / rest 9.8e-5・NPU: token0 2.59e-2 / rest 4.14e-3
//   (出典 docs/logs/anima-a1/export_meta.json verify_fp16_ir_cpu_f32 と bench_L128.json)。
// neg (n=37) は A1 未測。超えても閾値を緩めない (緩めるなら別途根拠を付けて決める)。
// 指標の定義は scripts/dollma_convert_anima_text_encoder.py compare_hidden (l.129-135):
//   token_rel = max_d |ref-got| / max_d |ref| を token 別に取り、token0 = 行 0・rest = 行 1..n-1 の最大。
//   cos_min = token 別 cosine の最小。
//
// 結果行: T2/T3/T4 は実行したら必ず "[T2] pos" / "[T3] CPU neg" 等の PASS/FAIL 行を出す
//   (SKIP を合格と見なさないため。実走の確認はこの行の有無で行う)。
// SKIP 規約: OV 無し・モデル無し・NPU 無しは [SKIP] (exit 0)。
//   DOLLAMA_ANIMA_GOLDEN 未設定は golden 系 (T2〜T5) のみ SKIP。設定済みで読めない・形状が想定外は FAIL。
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
    // qwen_tokens_from_ov (M2)
    {
        auto mk = [](int n, int L)
        {
            std::vector<int64_t> ids(L, 151643), mask(L, 0);
            for (int i = 0; i < n; ++i)
            {
                ids[i]  = 100 + i;
                mask[i] = 1;
            }
            return std::make_pair(ids, mask);
        };
        auto expect_throw = [&](const std::vector<int64_t>& ids, const std::vector<int64_t>& mask, const char* what)
        {
            bool thrown = false;
            try
            {
                qwen_tokens_from_ov(ids, mask);
            }
            catch (const std::exception&)
            {
                thrown = true;
            }
            check(thrown, std::string("T1 qwen_tokens_from_ov ") + what + " は例外");
        };
        auto             ok = mk(3, 8);
        const QwenTokens t  = qwen_tokens_from_ov(ok.first, ok.second);
        check(t.n == 3 && t.ids == ok.first && t.mask == ok.second, "T1 qwen_tokens_from_ov 通常");
        auto             empty = mk(0, 8);
        const QwenTokens te    = qwen_tokens_from_ov(empty.first, empty.second);
        check(te.n == 1 && te.mask[0] == 1 && te.ids[0] == 151643, "T1 qwen_tokens_from_ov n=0 は pad 1 個 mask=1");
        auto full = mk(8, 8);
        expect_throw(full.first, full.second, "n>=L");
        auto gap = mk(3, 8);
        gap.second[5] = 1;
        expect_throw(gap.first, gap.second, "mask が連続でない");
        auto badpad = mk(3, 8);
        badpad.first[6] = 42;
        expect_throw(badpad.first, badpad.second, "ids[n:] が pad でない");
        expect_throw({1, 2}, {1}, "長さ不一致");
    }
    // make_t5_tokens (L1)
    {
        const T5Tokens t = make_t5_tokens({5, 6});
        check(t.ids.size() == 3 && t.ids[2] == 1 && t.weights.size() == 3, "T1 make_t5_tokens ids/weights");
        bool all_one = true;
        for (float w : t.weights)
        {
            all_one = all_one && (w == 1.0f);
        }
        check(all_one, "T1 make_t5_tokens weights 全 1.0");
        check(make_t5_tokens(std::vector<int64_t>(511, 7)).ids.size() == 512, "T1 T5 長 512 は可");
        bool thrown = false;
        try
        {
            make_t5_tokens(std::vector<int64_t>(512, 7));  // eos 付与で 513
        }
        catch (const std::length_error&)
        {
            thrown = true;
        }
        check(thrown, "T1 T5 長 > 512 は length_error");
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
    double cos_min = 1.0;
    bool   finite = true;
};

// compare_hidden と同じ定義 (ref/got: [n,1024] f32)。
Rel compare_hidden(const std::vector<float>& ref, const std::vector<float>& got, int n)
{
    Rel    r;
    double dmax = 0.0, rmax = 0.0;
    for (int t = 0; t < n; ++t)
    {
        double tok_d = 0.0, tok_r = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (int k = 0; k < 1024; ++k)
        {
            const double a = ref[static_cast<size_t>(t) * 1024 + k];
            const double b = got[static_cast<size_t>(t) * 1024 + k];
            if (!std::isfinite(b))
            {
                r.finite = false;
            }
            dot += a * b;
            na += a * a;
            nb += b * b;
            tok_d = std::max(tok_d, std::fabs(a - b));
            tok_r = std::max(tok_r, std::fabs(a));
        }
        r.cos_min = std::min(r.cos_min, dot / std::max(std::sqrt(na) * std::sqrt(nb), 1e-30));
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
        double      tol_cos;
        const char* tag;
    };
    const Dev devs[] = {{"CPU", 2e-4, 2e-5, 0.999999, "T3"}, {"NPU", 1e-2, 5e-2, 0.9997, "T4"}};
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
            // tokenizer (既定 L=128・構築時に IR の L と照合済み) と encoder の L の一致
            check(enc.seq_len() == kAnimaQwenSeqLen, std::string(d.tag) + " encoder の L が tokenizer の L と不一致");
            for (const GoldenSide* g : {&pos, &neg})
            {
                const char*      side     = (g == &pos) ? "pos" : "neg";
                const QwenTokens tk       = make_qwen_padded(g->qwen_ids, enc.seq_len());
                const auto       out      = enc.encode(tk);
                const bool       shape_ok = out.size() == static_cast<size_t>(tk.n) * 1024;
                check(shape_ok, std::string(d.tag) + " encode 出力 [n,1024]");
                if (!shape_ok)
                {
                    std::cout << "[" << d.tag << "] " << d.name << " " << side << " FAIL (出力形状)\n";
                    continue;
                }
                const Rel  r  = compare_hidden(g->hidden, out, tk.n);
                const bool ok = r.finite && r.rest <= d.tol_rest && r.token0 <= d.tol_tok0 && r.cos_min >= d.tol_cos;
                std::cout << "[" << d.tag << "] " << d.name << " " << side << " " << (ok ? "PASS" : "FAIL")
                          << " n=" << tk.n << " token0_rel=" << r.token0 << " (<=" << d.tol_tok0
                          << ") rest_rel=" << r.rest << " (<=" << d.tol_rest << ") cos_min=" << r.cos_min
                          << " (>=" << d.tol_cos << ") rel_max(overall)=" << r.overall << "\n";
                check(ok, std::string(d.tag) + " " + d.name + " " + side + " 閾値超過または非有限");
            }
            bench(enc, make_qwen_padded(pos.qwen_ids, enc.seq_len()), d.name);
        }
        catch (const std::exception& e)
        {
            std::cout << "[" << d.tag << "] " << d.name << " FAIL (exception)\n";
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
            const char*                side = (g == &pos) ? "pos" : "neg";
            const auto                 q    = tok.tokenize_qwen(g->prompt);
            const std::vector<int64_t> q_raw(q.ids.begin(), q.ids.begin() + q.n);
            const auto                 t5    = tok.tokenize_t5(g->prompt);
            const bool                 q_ok  = (q_raw == g->qwen_ids);
            const bool                 t5_ok = (t5.ids == g->t5_ids);
            std::cout << "[T2] " << side << " " << ((q_ok && t5_ok) ? "PASS" : "FAIL") << " qwen n=" << q.n
                      << " (golden " << g->qwen_ids.size() << ", " << (q_ok ? "一致" : "不一致") << ") t5 n="
                      << t5.ids.size() << " (golden " << g->t5_ids.size() << ", " << (t5_ok ? "一致" : "不一致")
                      << ")\n";
            check(q_ok, std::string("T2 ") + side + " Qwen ids != golden");
            check(t5_ok, std::string("T2 ") + side + " T5 ids != golden");
        }
    }
    catch (const std::exception& e)
    {
        std::cout << "[T2] FAIL (exception)\n";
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
