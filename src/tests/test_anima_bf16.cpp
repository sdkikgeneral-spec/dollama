// bf16.hpp (bf16->f32 / f32->f16 RNE / cast 計数) 単体テスト + 実重み計数 (Anima A2-P K5)。純 C++・CUDA 不要。
//
// 検査:
//   1. bf16 全 65,536 パターン: bf16_to_f32 が double 参照 (符号・指数・仮数から組み立て) と一致
//   2. f16 全 65,536 パターン: f16_to_f32 が double 参照と一致
//   3. f32_to_f16_rne: 独立参照 (全 half 値の表 + 二分探索 + 偶数タイ) と一致
//        入力 = bf16 全 65,536 パターン + 隣接 half 値の中点・中点 +-1ulp (f32) 全て + 符号反転
//   4. 計数 (bf16_range_stats): bf16 全パターンの配列に対し double 参照の計数と全項目一致
//   5. 実重み計数 (任意): 環境変数 DOLLAMA_ANIMA_WEIGHTS = anima-base-v1.0.safetensors のパス。
//        未設定のみ [SKIP] (exit 0)。設定済みで読めない・名前表と不一致・BF16 でない・件数が 1 件でもずれたら FAIL。
//        期待 (A2-0・docs/anima-plan.md): cast_zero 7,945 / cast_inexact 1,180,042 / subnormal 15,198,412
//        (内訳 cast_zero: FP32 経路 1,847 / FP16 経路 6,098)・zeroing(<5.96e-8) 14,703・inf 0・nonfinite 0。
//   実行時は必ず "[test_anima_bf16] RESULT ..." 行を出す (SKIP は合格ではない)。
#include "io/bf16.hpp"
#include "io/safetensors.hpp"
#include "models/anima_dit_names.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace dollama;

namespace
{

int g_fail = 0;

void check(bool cond, const std::string& msg)
{
    if (!cond)
    {
        std::cerr << "[test_anima_bf16] FAIL: " << msg << "\n";
        ++g_fail;
    }
}

// ---- 独立参照 (double のみ・bf16.hpp の関数を使わない) ----
double ref_bf16(uint16_t b)
{
    const int sign = (b >> 15) & 1;
    const int e    = (b >> 7) & 0xff;
    const int m    = b & 0x7f;
    double    v;
    if (e == 0xff)
    {
        return m == 0 ? (sign ? -INFINITY : INFINITY) : NAN;
    }
    if (e == 0)
    {
        v = std::ldexp(static_cast<double>(m), -126 - 7);
    }
    else
    {
        v = std::ldexp(1.0 + m / 128.0, e - 127);
    }
    return sign ? -v : v;
}

double ref_f16(uint16_t h)
{
    const int sign = (h >> 15) & 1;
    const int e    = (h >> 10) & 0x1f;
    const int m    = h & 0x3ff;
    double    v;
    if (e == 31)
    {
        return m == 0 ? (sign ? -INFINITY : INFINITY) : NAN;
    }
    if (e == 0)
    {
        v = std::ldexp(static_cast<double>(m), -14 - 10);
    }
    else
    {
        v = std::ldexp(1.0 + m / 1024.0, e - 15);
    }
    return sign ? -v : v;
}

// 非負の有限 half 値 (コード 0..0x7bff) + 2^16 (コード 0x7c00 = inf 側) の昇順表。
struct HalfTable
{
    std::vector<double> val;  // index = 非負コード (0..0x7c00)
    HalfTable()
    {
        for (int c = 0; c <= 0x7bff; ++c)
        {
            val.push_back(ref_f16(static_cast<uint16_t>(c)));
        }
        val.push_back(65536.0);  // 仮想: 丸め先としての inf (オーバーフロー境界の判定用)
    }
};

// 独立参照: double x を half へ RNE。戻り = コード (符号込み)。NaN は呼ばない。
uint16_t ref_round_f16(const HalfTable& t, double x)
{
    const bool   neg = std::signbit(x);
    const double a   = std::fabs(x);
    if (std::isinf(a))
    {
        return static_cast<uint16_t>((neg ? 0x8000 : 0) | 0x7c00);
    }
    // a 以上の最小要素
    const size_t hi = static_cast<size_t>(std::lower_bound(t.val.begin(), t.val.end(), a) - t.val.begin());
    uint16_t     code;
    if (hi >= t.val.size())
    {
        code = 0x7c00;  // 65536 超 = inf
    }
    else if (t.val[hi] == a)
    {
        code = static_cast<uint16_t>(hi);
    }
    else
    {
        const size_t lo = hi - 1;  // a > 0 かつ val[0] = 0 なので hi >= 1
        const double dl = a - t.val[lo];
        const double dh = t.val[hi] - a;
        if (dl < dh)
        {
            code = static_cast<uint16_t>(lo);
        }
        else if (dh < dl)
        {
            code = static_cast<uint16_t>(hi);
        }
        else
        {
            code = static_cast<uint16_t>((lo & 1) == 0 ? lo : hi);  // タイは偶数コード
        }
    }
    return static_cast<uint16_t>((neg ? 0x8000 : 0) | code);
}

void test_bf16_f16_decode()
{
    int bad_b = 0;
    int bad_h = 0;
    for (uint32_t i = 0; i < 65536; ++i)
    {
        const uint16_t c  = static_cast<uint16_t>(i);
        const float    fb = bf16_to_f32(c);
        const double   rb = ref_bf16(c);
        if (std::isnan(rb) ? !std::isnan(fb) : static_cast<double>(fb) != rb)
        {
            ++bad_b;
        }
        const float  fh = f16_to_f32(c);
        const double rh = ref_f16(c);
        if (std::isnan(rh) ? !std::isnan(fh) : static_cast<double>(fh) != rh)
        {
            ++bad_h;
        }
    }
    check(bad_b == 0, "bf16_to_f32 が double 参照と不一致: " + std::to_string(bad_b) + " / 65536");
    check(bad_h == 0, "f16_to_f32 が double 参照と不一致: " + std::to_string(bad_h) + " / 65536");
    std::cout << "[bf16] decode 全 65536 パターン: bf16 不一致 " << bad_b << " / f16 不一致 " << bad_h << "\n";
}

void test_f32_to_f16()
{
    const HalfTable t;
    int64_t         n   = 0;
    int64_t         bad = 0;
    auto            one = [&](float f)
    {
        const uint16_t got = f32_to_f16_rne(f);
        const uint16_t exp = ref_round_f16(t, static_cast<double>(f));
        ++n;
        if (got != exp)
        {
            if (bad < 5)
            {
                std::cerr << "  mismatch f=" << f << " got=0x" << std::hex << got << " exp=0x" << exp << std::dec << "\n";
            }
            ++bad;
        }
    };
    // (a) bf16 全パターン (有限のみ)
    for (uint32_t i = 0; i < 65536; ++i)
    {
        const float f = bf16_to_f32(static_cast<uint16_t>(i));
        if (std::isfinite(f))
        {
            one(f);
        }
    }
    // (b) 隣接 half 値の中点と中点 +-1ulp (f32)・正負。中点は f32 で厳密に表せる (half 2 値の和 / 2)
    for (size_t c = 0; c + 1 < t.val.size(); ++c)
    {
        const double mid_d = (t.val[c] + t.val[c + 1]) / 2.0;
        const float  mid   = static_cast<float>(mid_d);
        if (static_cast<double>(mid) != mid_d)
        {
            ++bad;
            std::cerr << "  midpoint not exact in f32 at code " << c << "\n";
            continue;
        }
        const float up = std::nextafter(mid, INFINITY);
        const float dn = std::nextafter(mid, 0.0f);
        for (float f : {mid, up, dn})
        {
            one(f);
            one(-f);
        }
    }
    // (c) 端: 最大 half・65519・65520・大値・f32 サブノーマル・最小 f32 正規数・0
    for (float f : {65504.0f, 65519.0f, 65520.0f, 65536.0f, 1e30f, 3.4e38f, 1e-45f, 1.17549435e-38f, 0.0f})
    {
        one(f);
        one(-f);
    }
    check(bad == 0, "f32_to_f16_rne が独立参照と不一致: " + std::to_string(bad) + " / " + std::to_string(n));
    // inf / NaN
    check(f32_to_f16_rne(INFINITY) == 0x7c00 && f32_to_f16_rne(-INFINITY) == 0xfc00, "inf の変換");
    const uint16_t nn = f32_to_f16_rne(NAN);
    check((nn & 0x7c00) == 0x7c00 && (nn & 0x3ff) != 0, "NaN は NaN のまま");
    std::cout << "[bf16] f32->f16 RNE 照合 " << n << " 入力: 不一致 " << bad << "\n";
}

void test_stats_vs_reference()
{
    const HalfTable       t;
    std::vector<uint16_t> all(65536);
    for (uint32_t i = 0; i < 65536; ++i)
    {
        all[i] = static_cast<uint16_t>(i);
    }
    const Bf16RangeStats s = bf16_range_stats(all.data(), all.size());

    Bf16RangeStats r;
    r.numel                 = all.size();
    const double kMinNormal = std::ldexp(1.0, -14);
    for (uint16_t c : all)
    {
        const double v = ref_bf16(c);
        if (v == 0.0)
        {
            ++r.exact_zero;
        }
        if (!std::isfinite(v))
        {
            ++r.nonfinite;
            continue;
        }
        const double a = std::fabs(v);
        if (a > 65504.0)
        {
            ++r.gt_fp16max;
        }
        if (a > 0 && a < kMinNormal)
        {
            ++r.subnormal;
        }
        // zeroing の閾値は f32 に丸めた 5.96e-08 (bf16.hpp の定義)。bf16 値は f32 厳密なので double 比較で同値
        if (a > 0 && a < static_cast<double>(5.96e-08f))
        {
            ++r.zeroing;
        }
        const uint16_t h = ref_round_f16(t, v);
        if ((h & 0x7fff) == 0x7c00)
        {
            ++r.cast_inf;
        }
        if (v != 0.0 && (h & 0x7fff) == 0)
        {
            ++r.cast_zero;
        }
        if (ref_f16(h) != v)
        {
            ++r.cast_inexact;
        }
    }
    auto eq = [&](const char* name, uint64_t a, uint64_t b)
    {
        check(a == b, std::string("計数 ") + name + ": 実装 " + std::to_string(a) + " vs 参照 " + std::to_string(b));
    };
    eq("numel", s.numel, r.numel);
    eq("exact_zero", s.exact_zero, r.exact_zero);
    eq("nonfinite", s.nonfinite, r.nonfinite);
    eq("gt_fp16max", s.gt_fp16max, r.gt_fp16max);
    eq("subnormal", s.subnormal, r.subnormal);
    eq("zeroing", s.zeroing, r.zeroing);
    eq("cast_inf", s.cast_inf, r.cast_inf);
    eq("cast_zero", s.cast_zero, r.cast_zero);
    eq("cast_inexact", s.cast_inexact, r.cast_inexact);
    // 構造上の既知値: ±0 の 2 件・bf16 の NaN/Inf は指数 0xff の 2*128=256 件
    check(s.exact_zero == 2 && s.nonfinite == 256, "全パターンの ±0 / 非有限の件数 (2 / 256)");
    std::cout << "[bf16] 全 65536 パターン計数: cast_zero=" << s.cast_zero << " cast_inexact=" << s.cast_inexact
              << " subnormal=" << s.subnormal << " cast_inf=" << s.cast_inf << " (参照と一致を検査)\n";
}

// 実重み計数。戻り: 0 = 実行 / 1 = SKIP (未設定)。FAIL は g_fail を加算。
int test_real_weights()
{
    const char* env = std::getenv("DOLLAMA_ANIMA_WEIGHTS");
    if (!env || !*env)
    {
        std::cout << "[test_anima_bf16] RESULT real_weights: SKIP (DOLLAMA_ANIMA_WEIGHTS 未設定・実重み計数は未検査)\n";
        return 1;
    }
    try
    {
        const int fail_before = g_fail;  // 実重み部分だけの失敗で RESULT を判定する
        SafeTensors st(env);

        const std::vector<std::string> want = anima_dit_ondisk_names();
        const std::set<std::string>    want_set(want.begin(), want.end());
        const std::vector<std::string> have = st.names();
        const std::set<std::string>    have_set(have.begin(), have.end());
        check(have.size() == kAnimaWeightCount, "重みファイルの tensor 数 " + std::to_string(have.size()) + " != 685");
        check(have_set == want_set, "重みファイルのキー集合が名前表と不一致");

        Bf16RangeStats total;
        Bf16RangeStats p32;
        Bf16RangeStats p16;
        for (const std::string& name : have)
        {
            if (st.dtype(name) != StDtype::BF16)
            {
                check(false, "dtype が BF16 でない: " + name);
                continue;
            }
            const auto path = anima_dit_path(name);
            if (!path)
            {
                check(false, "名前表に無い: " + name);
                continue;
            }
            size_t         nbytes = 0;
            const uint8_t* p      = st.tensor_bytes(name, nbytes);
            // アライメントを仮定せず uint16 へコピー (LE 前提)
            std::vector<uint16_t> w(nbytes / 2);
            for (size_t i = 0; i < w.size(); ++i)
            {
                w[i] = static_cast<uint16_t>(p[2 * i] | (p[2 * i + 1] << 8));
            }
            const Bf16RangeStats s = bf16_range_stats(w.data(), w.size());
            total += s;
            if (*path == AnimaWeightPath::F32)
            {
                p32 += s;
            }
            else
            {
                p16 += s;
            }
        }
        auto eq = [&](const char* name, uint64_t got, uint64_t exp)
        {
            check(got == exp, std::string("実重み ") + name + ": 実測 " + std::to_string(got) + " != 期待 " + std::to_string(exp));
        };
        eq("numel", total.numel, 2091068928ULL);
        eq("exact_zero", total.exact_zero, 376);
        eq("cast_zero", total.cast_zero, 7945);
        eq("cast_inexact", total.cast_inexact, 1180042);
        eq("subnormal", total.subnormal, 15198412);
        eq("cast_zero (FP32 経路)", p32.cast_zero, 1847);
        eq("cast_zero (FP16 経路)", p16.cast_zero, 6098);
        eq("zeroing (<5.96e-8)", total.zeroing, 14703);
        eq("nonfinite", total.nonfinite, 0);
        eq("gt_fp16max", total.gt_fp16max, 0);
        eq("cast_inf", total.cast_inf, 0);
        std::cout << "[test_anima_bf16] RESULT real_weights: " << (g_fail > fail_before ? "FAIL" : "PASS") << " cast_zero=" << total.cast_zero
                  << " (FP32 経路 " << p32.cast_zero << " / FP16 経路 " << p16.cast_zero << ") cast_inexact=" << total.cast_inexact
                  << " subnormal=" << total.subnormal << " zeroing=" << total.zeroing << " numel=" << total.numel << "\n";
    }
    catch (const std::exception& e)
    {
        check(false, std::string("DOLLAMA_ANIMA_WEIGHTS が設定されているが読めない: ") + env + " (" + e.what() + ")");
        std::cout << "[test_anima_bf16] RESULT real_weights: FAIL (読込失敗)\n";
    }
    return 0;
}

}  // namespace

int main()
{
    test_bf16_f16_decode();
    test_f32_to_f16();
    test_stats_vs_reference();
    const int skipped = test_real_weights();
    std::cout << "[test_anima_bf16] RESULT " << (g_fail ? "FAIL" : "PASS") << " (fail=" << g_fail
              << ", real_weights=" << (skipped ? "SKIPPED" : "RUN") << ")\n";
    return g_fail ? 1 : 0;
}
