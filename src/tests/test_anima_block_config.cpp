// AnimaBlockConfig と anima_parity_common.hpp の単体テスト (Anima A2-2 / H1)。純 C++・CUDA 不要。
//
// 検査:
//   1. 既定は BranchOut::F32
//   2. from_env_value / from_env の解釈 (f16 / f32 / 未設定 = 既定)・不正値 (空・大文字・未知) は例外 (黙って既定へ戻さない)
//   3. parity_common の指標 (rel_l2・cos・gate 掛け・行選択・delta・FP16 ulp・massive 行・median)
//   4. 判定の純関数 (ゲート A / B1 / B2 / R)・固定閾値の値・NaN の扱い
//   5. json 読み込み: ruler の massive 添字の長さ検査・slim manifest の VALID / INVALID / capture_phase・N_floor schema
#include "infer/anima_block_config.hpp"

#include "io/bf16.hpp"
#include "tests/anima_parity_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace dollama;
using namespace dollama::anima_parity;

namespace
{

int g_fail = 0;

void check(bool cond, const std::string& msg)
{
    if (!cond)
    {
        std::cerr << "[test_anima_block_config] FAIL: " << msg << "\n";
        ++g_fail;
    }
}

bool close(double a, double b, double tol)
{
    return std::fabs(a - b) <= tol;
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

void set_env(const char* k, const char* v)
{
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

void unset_env(const char* k)
{
#ifdef _WIN32
    _putenv_s(k, "");  // Windows では空文字 = 削除
#else
    unsetenv(k);
#endif
}

void test_config()
{
    AnimaBlockConfig c;
    check(c.branch_out == BranchOut::F32, "既定は F32");
    check(AnimaBlockConfig::from_env_value(nullptr).branch_out == BranchOut::F32, "未設定は既定 F32");
    check(AnimaBlockConfig::from_env_value("f32").branch_out == BranchOut::F32, "f32");
    check(AnimaBlockConfig::from_env_value("f16").branch_out == BranchOut::F16, "f16");
    check(throws([] { AnimaBlockConfig::from_env_value(""); }), "空文字は不正");
    check(throws([] { AnimaBlockConfig::from_env_value("F16"); }), "大文字は不正");
    check(throws([] { AnimaBlockConfig::from_env_value("bf16"); }), "未知値は不正");
    check(throws([] { AnimaBlockConfig::from_env_value(" f16"); }), "空白付きは不正");
    check(std::string(branch_out_name(BranchOut::F16)) == "f16" && std::string(branch_out_name(BranchOut::F32)) == "f32", "branch_out_name");

    // from_env (実 env)
    unset_env("DOLLAMA_ANIMA_BRANCH_OUT");
    check(AnimaBlockConfig::from_env().branch_out == BranchOut::F32, "from_env 未設定 = F32");
    set_env("DOLLAMA_ANIMA_BRANCH_OUT", "f16");
    check(AnimaBlockConfig::from_env().branch_out == BranchOut::F16, "from_env f16");
    set_env("DOLLAMA_ANIMA_BRANCH_OUT", "f32");
    check(AnimaBlockConfig::from_env().branch_out == BranchOut::F32, "from_env f32");
    set_env("DOLLAMA_ANIMA_BRANCH_OUT", "bogus");
    check(throws([] { AnimaBlockConfig::from_env(); }), "from_env 不正値は例外");
    unset_env("DOLLAMA_ANIMA_BRANCH_OUT");
    // 既定構築は env を読まない
    set_env("DOLLAMA_ANIMA_BRANCH_OUT", "f16");
    check(AnimaBlockConfig().branch_out == BranchOut::F32, "既定構築は env を読まない");
    unset_env("DOLLAMA_ANIMA_BRANCH_OUT");
}

void test_metrics()
{
    const float a[4] = {1, 2, 3, 4};
    const float r[4] = {1, 2, 3, 5};
    const Metric m   = measure_flat(a, r, 4);
    check(close(m.rel_l2, 1.0 / std::sqrt(39.0), 1e-12), "rel_l2");
    check(m.finite, "finite");
    check(close(m.max_abs, 1.0, 1e-12), "max_abs");
    check(measure_flat(r, r, 4).rel_l2 == 0.0, "同一は 0");
    const float z[2] = {0, 0}, nz[2] = {0, 1};
    check(std::isinf(measure_flat(nz, z, 2).rel_l2), "ref=0 で a!=0 は inf");
    const float nan1[2] = {std::nanf(""), 1};
    check(!measure_flat(nan1, r, 2).finite && std::isinf(measure_flat(nan1, r, 2).rel_l2), "NaN は非有限・inf");
    check(count_nonfinite(nan1, 2) == 1, "count_nonfinite");

    // gate 掛け: [S=2, C=2]。gate=[2,0] なら 2 列目は無視
    const float A[4] = {1, 100, 1, 100}, B[4] = {2, 0, 2, 0};
    const float g[2] = {2.0f, 0.0f};
    const Metric mg  = measure<float, float>(g, A, B, 2, 2, RowSel::all_rows(2));
    check(close(mg.rel_l2, 0.5, 1e-12), "gate 掛け (列 0 だけが効く)");

    // 行選択
    const float P[4] = {1, 1, 10, 10}, Q[4] = {1, 1, 11, 11};
    const std::vector<int64_t> idx{1};
    check(close(measure<float, float>(nullptr, P, Q, 2, 2, RowSel::only(idx, 2)).rel_l2, std::sqrt(2.0) / std::sqrt(242.0), 1e-12), "only(row1)");
    check(measure<float, float>(nullptr, P, Q, 2, 2, RowSel::except(idx, 2)).rel_l2 == 0.0, "except(row1) = row0 は一致");
    check(RowSel::only(idx, 2).count == 1 && RowSel::except(idx, 2).count == 1, "RowSel.count");
    check(throws([&] { RowSel::only(std::vector<int64_t>{5}, 2); }), "範囲外添字は例外");

    // delta: 大きな in の上の小さな差 (float で引くと壊れる量)
    const float in[2] = {1e6f, 1e6f}, o1[2] = {1e6f + 0.0625f, 1e6f}, o2[2] = {1e6f + 0.125f, 1e6f};
    check(close(measure_delta(in, o1, o2, 2).rel_l2, 0.5, 1e-9), "delta rel_l2");

    // median / massive
    check(close(median_of({1, 3, 2, 4}), 2.5, 1e-12) && close(median_of({5, 1, 3}), 3.0, 1e-12), "median");
    std::vector<float> x(4 * 2, 1.0f);
    x[2 * 2] = 100.0f;  // 行 2 が massive
    const auto mr = massive_rows(x.data(), 4, 2, 32.0);
    check(mr.size() == 1 && mr[0] == 2, "massive_rows");
}

void test_ulp()
{
    check(half_ulp_distance(0x3c00, 0x3c00) == 0, "ulp 0");
    check(half_ulp_distance(0x3c00, 0x3c02) == 2, "ulp 2");
    check(half_ulp_distance(0x0000, 0x8000) == 0, "+0 と -0");
    check(half_ulp_distance(0x0001, 0x8001) == 2, "符号をまたぐ");
    check(half_ulp_distance(0x7c00, 0x7c00) == 0 && half_ulp_distance(0x7c00, 0x7bff) > 1000, "inf");
    const float    ref[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const uint16_t a[4]   = {f32_to_f16_rne(1.0f), f32_to_f16_rne(2.0f), f32_to_f16_rne(3.0f), static_cast<uint16_t>(f32_to_f16_rne(4.0f) + 3)};
    const UlpStat  st     = compare_half(a, ref, 4, f32_to_f16_rne);
    check(st.n == 4 && st.mismatch == 1 && st.max_ulp == 3, "compare_half");
    check(!judge_r(st), "3 ulp・25% は R 不合格");
    UlpStat ok;
    ok.n = 1000; ok.mismatch = 20; ok.max_ulp = 2;
    check(judge_r(ok), "2% ちょうど・2 ulp は R 合格");
    ok.mismatch = 21;
    check(!judge_r(ok), "2.1% は不合格");
    ok.mismatch = 1; ok.max_ulp = 3;
    check(!judge_r(ok), "3 ulp は不合格");
}

void test_sha256()
{
    const std::string abc = "abc";
    check(sha256_hex(reinterpret_cast<const uint8_t*>(abc.data()), abc.size()) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
    check(sha256_hex(nullptr, 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 空");
    const std::string two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";  // 56 バイト (パディングが 2 ブロックにまたがる)
    check(sha256_hex(reinterpret_cast<const uint8_t*>(two.data()), two.size()) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "sha256 56 バイト");
    const std::vector<uint8_t> mil(1000000, 'a');
    check(sha256_hex(mil.data(), mil.size()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "sha256 100 万個の a");
    check(expected_blocks() == std::set<int>({0, 15, 25, 27}), "期待 block 集合");
}

void test_judges()
{
    check(kGateMTol == 1e-6 && kB1SimFraction == 0.25 && kB1FloorMult == 4.0 && kB1HoldFraction == 0.5, "閾値定数 (計画で固定)");
    check(kB2FloorMult == 4.0 && kB2Ratio == 0.5 && kRMismatchFrac == 0.02 && kRMaxUlp == 2, "閾値定数 B2 / R (計画で固定)");
    check(judge_a(0.001, 0.002) && judge_a(0.002, 0.002) && !judge_a(0.003, 0.002), "gate A");
    check(!judge_a(std::nan(""), 0.002) && !judge_a(0.001, std::nan("")), "gate A の NaN は不合格");
    check(close(b1_limit(0.01, 1e-4), 0.0025, 1e-15), "b1_limit は 0.25 x sim");
    check(close(b1_limit(0.0001, 1e-4), 4e-4, 1e-15), "b1_limit は 4 x floor");
    check(judge_b1(0.001, 0.002, 0.01, 0.02) == Verdict::Pass, "B1 pass");
    check(judge_b1(0.003, 0.002, 0.009, 0.02) == Verdict::Hold, "B1 超過・物差しの 0.5 倍以内は HOLD");
    check(judge_b1(0.003, 0.002, 0.011, 0.02) == Verdict::Fail, "B1 超過・0.5 倍超は FAIL");
    check(judge_b1(std::nan(""), 0.002, 0.001, 0.02) == Verdict::Fail, "rel_cpp_sim が NaN は FAIL (HOLD にしない)");
    check(judge_b1(0.003, 0.002, std::nan(""), 0.02) == Verdict::Fail, "golden 側が NaN は FAIL");
    check(b2_applicable(5e-4, 1e-4) && !b2_applicable(4e-4, 1e-4), "B2 対象は 4 x floor 超だけ");
    check(judge_b2(0.1, 0.3) && !judge_b2(0.15, 0.3) && !judge_b2(0.1, std::nan("")), "B2");
    check(worse(Verdict::Pass, Verdict::Hold) == Verdict::Hold && worse(Verdict::Fail, Verdict::Hold) == Verdict::Fail, "worse");

    ComboResult r;
    r.block = 25; r.phase = "uncond"; r.input = "iso"; r.scheme = "f16out";
    r.add(Verdict::Hold, "B1(ff)");
    r.add(Verdict::Pass, "x");
    const std::string line = format_result_line(r);
    check(line.rfind("[A22] b25 uncond iso f16out HOLD", 0) == 0, "結果行の書式: " + line);
    check(line.find("HOLD:B1(ff)") != std::string::npos, "結果行に理由");
}

// ---- R' / B2' の純関数 (D1 / D2) ----
void test_rprime()
{
    // ulp16: 2^-14 前後・0・負・大きい値
    const double mn = std::ldexp(1.0, -14);
    check(ulp16(0.0) == std::ldexp(1.0, -24), "ulp16(0) = 2^-24");
    check(ulp16(-0.0) == std::ldexp(1.0, -24), "ulp16(-0) = 2^-24");
    check(ulp16(mn) == std::ldexp(1.0, -24), "ulp16(2^-14) = 2^-24 (正規数の下端 e=-14 -> -14-10)");
    check(ulp16(std::nextafter(mn, 0.0)) == std::ldexp(1.0, -24), "ulp16(2^-14 の直下) = 2^-24 (副正規)");
    check(ulp16(std::nextafter(mn, 1.0)) == std::ldexp(1.0, -24), "ulp16(2^-14 の直上) = 2^-24");
    check(ulp16(std::ldexp(1.0, -13)) == std::ldexp(1.0, -23), "ulp16(2^-13) = 2^-23");
    check(ulp16(1.0) == std::ldexp(1.0, -10) && ulp16(-1.0) == std::ldexp(1.0, -10), "ulp16(+-1) = 2^-10");
    check(ulp16(std::nextafter(2.0, 0.0)) == std::ldexp(1.0, -10), "ulp16(2 の直下) = 2^-10");
    check(ulp16(2.0) == std::ldexp(1.0, -9), "ulp16(2) = 2^-9");
    check(ulp16(1.5) == std::ldexp(1.0, -10), "ulp16(1.5) = 2^-10");
    check(ulp16(65504.0) == 32.0, "ulp16(65504) = 2^5");
    check(std::isinf(ulp16(std::numeric_limits<double>::infinity())), "ulp16(inf) = inf");
    // 実際の FP16 の隣接値の差と一致する (正規数の全指数)
    for (int e = -14; e <= 14; ++e)
    {
        const float    x = std::ldexp(1.5f, e);
        const uint16_t h = f32_to_f16_rne(x);
        const double   d = static_cast<double>(f16_to_f32(static_cast<uint16_t>(h + 1))) - static_cast<double>(f16_to_f32(h));
        check(ulp16(x) == d, "ulp16 は FP16 の隣接値の差に一致 e=" + std::to_string(e));
    }

    // pair_norm: d と d+64 の対で共有する値の定義
    check(close(rope_pair_norm(3.0, 4.0), 5.0, 1e-15), "pair_norm 3-4-5");
    check(rope_pair_norm(-3.0, 4.0) == rope_pair_norm(4.0, -3.0), "pair_norm は符号と順序に依らない");

    // r の分母: sqrt(2)*ulp16(pn) + ulp16(|y|)。r = 2 / 4 ちょうど
    {
        const double pn = 1.0, y = 0.5;
        const double den = std::sqrt(2.0) * ulp16(pn) + ulp16(y);
        check(r_ratio(2.0 * den, pn, y) == 2.0, "r = 2 ちょうど");
        check(r_ratio(4.0 * den, pn, y) == 4.0, "r = 4 ちょうど");
        check(r_ratio(0.0, pn, y) == 0.0, "r = 0");
        check(r_ratio(den, pn, -y) == 1.0, "y の符号は ulp16 で無視される");
    }

    // r_element
    {
        const uint16_t one = f32_to_f16_rne(1.0f);
        check(r_element(one, 1.0f, 1.0) == 0.0, "r_element 一致 = 0");
        const uint16_t next = static_cast<uint16_t>(one + 1);  // 1 + 2^-10
        const double   r    = r_element(next, 1.0f, 1.0);
        check(close(r, std::ldexp(1.0, -10) / (std::sqrt(2.0) * std::ldexp(1.0, -10) + std::ldexp(1.0, -10)), 1e-12), "r_element 1 ulp ずれ");
        check(std::isinf(r_element(static_cast<uint16_t>(0x7c00), 1.0f, 1.0)), "r_element: C++ が inf なら inf");
        check(r_element(static_cast<uint16_t>(0x7c00), std::numeric_limits<float>::infinity(), 1.0) == 0.0, "r_element: 同じ inf は 0");
    }

    // RStats / judge_rprime の境界
    {
        RStats a(16, 1);
        for (int i = 0; i < 100000; ++i)
        {
            a.add(0.5, 0, 0, 0);
        }
        check(judge_rprime(a) == RPrime::Premise, "全 r=0.5 は PREMISE");
        RStats b = a;
        b.add(2.0, 0, 0, 0);  // r = 2 ちょうど (r > 1 は 1 件 / n = 100001 -> 比率は 1e-5 をわずかに下回る)
        check(b.n_gt1 == 1 && b.n_gt4 == 0 && b.max_r == 2.0, "r=2 は g1 のみ");
        check(judge_rprime(b) == RPrime::Premise, "max r = 2 ちょうど・比率 9.99990e-6 は PREMISE");
        RStats c = a;
        c.add(1.0, 0, 0, 0);  // r = 1 ちょうどは r > 1 に数えない
        check(c.n_gt1 == 0, "r = 1 ちょうどは r>1 でない");
        c.add(std::nextafter(1.0, 2.0), 0, 0, 0);
        check(c.n_gt1 == 1, "r = 1 + eps は r>1");
        // 比率ちょうど 1e-5: n = 100000 のうち 1 件が r>1
        RStats e(16, 1);
        for (int i = 0; i < 99999; ++i)
        {
            e.add(0.1, 0, 0, 0);
        }
        e.add(1.5, 0, 0, 0);
        check(e.n == 100000 && e.n_gt1 == 1 && e.frac_gt1() == 1e-5, "比率 1e-5 ちょうど");
        check(judge_rprime(e) == RPrime::Premise, "比率 1e-5 ちょうどは PREMISE (<=)");
        e.add(1.5, 0, 0, 0);  // 2 件 / 100001 > 1e-5
        check(judge_rprime(e) == RPrime::Mid, "比率 > 1e-5 は MID");
        // max r の境界は、割合条件が効かない大母集団 (r=0.5 が 100000 件) に 1 件足して突く
        RStats f = a;
        f.add(std::nextafter(2.0, 3.0), 0, 0, 0);
        check(f.n_gt1 == 1 && f.max_r > 2.0 && judge_rprime(f) == RPrime::Mid, "max r が 2 をわずかに超えると MID (比率は 1e-5 以下)");
        RStats g = a;
        g.add(4.0, 0, 0, 0);
        check(g.n_gt4 == 0 && judge_rprime(g) == RPrime::Mid, "r = 4 ちょうどは IMPL でない (MID)");
        RStats g2 = a;
        g2.add(std::nextafter(4.0, 5.0), 0, 0, 0);
        check(g2.n_gt4 == 1 && judge_rprime(g2) == RPrime::Impl, "r > 4 が 1 件で IMPL");
        check(judge_rprime(RStats(16, 1)) == RPrime::Impl, "要素 0 件は IMPL");
        RStats h(16, 1);
        h.add(std::numeric_limits<double>::infinity(), 0, 0, 0);
        check(judge_rprime(h) == RPrime::Impl, "r = inf は IMPL");
        check(rprime_verdict(RPrime::Premise) == Verdict::Pass && rprime_verdict(RPrime::Mid) == Verdict::Hold &&
                  rprime_verdict(RPrime::Impl) == Verdict::Fail,
              "R' -> 総合判定の写像");
        check(std::string(rprime_name(RPrime::Premise)) == "PREMISE" && std::string(rprime_name(RPrime::Mid)) == "MID" &&
                  std::string(rprime_name(RPrime::Impl)) == "IMPL",
              "R' 表記");
    }

    // 偏り区分: 軸・grid・head
    {
        check(rope_axis_of_d(0) == 0 && rope_axis_of_d(21) == 0 && rope_axis_of_d(22) == 1 && rope_axis_of_d(42) == 1 && rope_axis_of_d(43) == 2 &&
                  rope_axis_of_d(63) == 2,
              "RoPE 軸区間 (前半)");
        check(rope_axis_of_d(64) == 0 && rope_axis_of_d(85) == 0 && rope_axis_of_d(86) == 1 && rope_axis_of_d(106) == 1 && rope_axis_of_d(107) == 2 &&
                  rope_axis_of_d(127) == 2,
              "RoPE 軸区間 (後半は前半の複製)");
        RStats s(16, 1);
        s.add(3.0, 5, 64 * 3 + 9, 100);  // head5・d 後半 (100-64=36 -> h 軸)・grid h=3,w=9
        check(s.head[5].g1 == 1 && s.dhalf[1].g1 == 1 && s.axis[1].g1 == 1 && s.hmod[3].g1 == 1 && s.wmod[1].g1 == 1 && s.tpos[0].g1 == 1,
              "区分: head / d 後半 / 軸 h / grid h%8=3 / w%8=1 / t=0");
        check(s.n_gt4 == 0 && s.head[5].g4 == 0, "r=3 は g4 でない");
        s.add(5.0, 15, 4095, 0);
        check(s.head[15].g4 == 1 && s.hmod[63 % 8].g4 == 1 && s.wmod[63 % 8].g4 == 1 && s.axis[0].g4 == 1 && s.dhalf[0].g4 == 1, "区分: 末尾 token (h=63,w=63)");
        check(format_r_bias(s).find("head[5:1/0") != std::string::npos, "偏り表示の書式");
    }

    // compute_r_stats: d と d+64 が同じ pair_norm を使う (相方が大きいと自分の分母も大きくなる)
    {
        const int             H = 1, S = 1, Dh = 128;
        std::vector<float>    sim(Dh, 0.0f);
        std::vector<uint16_t> cpp(Dh, f32_to_f16_rne(0.0f));
        sim[3 + 64] = 1000.0f;  // pair_norm = 1000
        cpp[3]      = f32_to_f16_rne(0.25f);  // d=3 側は sim = 0 だが相方が大きいので分母が大きい
        cpp[3 + 64] = f32_to_f16_rne(1000.0f);
        const RStats st     = compute_r_stats(cpp.data(), sim.data(), H, S, Dh);
        const double expect = 0.25 / (std::sqrt(2.0) * ulp16(1000.0) + ulp16(0.0));
        check(st.n == 128 && close(st.max_r, expect, 1e-12), "compute_r_stats: 相方の大きさで分母が決まる");
        check(st.max_r < 1.0, "pair_norm 共有で丸め幅内なら r < 1");
        check(throws([&] { compute_r_stats(cpp.data(), sim.data(), 1, 1, 64); }), "Dh != 128 は例外");
    }

    // golden RoPE 表の関係 (cos / sin とも d と d+64 が bit 一致)
    {
        const int          S = 2, Dh = 128;
        std::vector<float> c(S * Dh), s(S * Dh);
        for (int i = 0; i < S; ++i)
        {
            for (int d = 0; d < 64; ++d)
            {
                c[i * Dh + d] = c[i * Dh + d + 64] = std::cos(0.1f * (d + 1) * (i + 1));
                s[i * Dh + d] = s[i * Dh + d + 64] = std::sin(0.1f * (d + 1) * (i + 1));
            }
        }
        RopeTableRelations r = check_rope_table_relations(c.data(), s.data(), S, Dh);
        check(r.cos_bad == 0 && r.sin_bad == 0, "RoPE 表の関係: 一致");
        s[1 * Dh + 70] = std::nextafter(s[1 * Dh + 70], 2.0f);  // 1 bit ずらす
        r              = check_rope_table_relations(c.data(), s.data(), S, Dh);
        check(r.cos_bad == 0 && r.sin_bad == 1, "RoPE 表の関係: sin の 1 bit 違いを検出");
        c[0 * Dh + 5] = -c[0 * Dh + 5];
        r             = check_rope_table_relations(c.data(), s.data(), S, Dh);
        check(r.cos_bad == 1, "RoPE 表の関係: cos の違いを検出");
        // -0 と +0 は bit が違う
        std::vector<float> c2(Dh, 1.0f), s2(Dh, 0.0f);
        s2[64] = -0.0f;
        check(check_rope_table_relations(c2.data(), s2.data(), 1, Dh).sin_bad == 1, "+0 と -0 は bit 不一致");
        // t 軸の恒等
        std::vector<float> c3(Dh, 0.5f), s3(Dh, 0.5f);
        for (int d = 0; d < Dh; ++d)
        {
            if (rope_axis_of_d(d) == 0)
            {
                c3[d] = 1.0f;
                s3[d] = 0.0f;
            }
        }
        check(count_rope_t_axis_nonidentity(c3.data(), s3.data(), 1, Dh) == 0, "t 軸恒等: 成立");
        c3[21] = 0.99f;
        check(count_rope_t_axis_nonidentity(c3.data(), s3.data(), 1, Dh) == 1, "t 軸恒等: 破れを検出");
    }

    // layout 文字列
    check(parse_head_layout("B,H,S,Dh") == HeadLayout::BHSD && parse_head_layout("B,S,H,Dh") == HeadLayout::BSHD &&
              parse_head_layout("(unknown)") == HeadLayout::Unknown && parse_head_layout("") == HeadLayout::Unknown,
          "parse_head_layout");

    // B2': 表現可能判定・ulp 判定
    {
        const std::vector<float> rep = {0.0f, 1.0f, -2.5f, f16_to_f32(0x0001), f16_to_f32(0x7bff), 1.0f + std::ldexp(1.0f, -10)};
        check(count_unrepresentable_f16(rep.data(), rep.size()) == 0, "FP16 表現可能: 全て可 (副正規・最大値含む)");
        const std::vector<float> non = {1.0f + std::ldexp(1.0f, -11), 70000.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()};
        check(count_unrepresentable_f16(non.data(), non.size()) == 4, "FP16 表現不可: 1+2^-11 / 65504 超 / NaN / inf");
        const float nz = -0.0f;
        check(count_unrepresentable_f16(&nz, 1) == 0, "-0 は表現可能");

        const float        base = 1.0f;
        std::vector<float> y32 = {base, base, base};
        std::vector<float> y16 = {base, base, base};
        size_t             unrep = 99;
        UlpStat            st    = b2prime_stat(y32.data(), y16.data(), 3, unrep);
        check(st.mismatch == 0 && st.max_ulp == 0 && unrep == 0 && judge_b2prime(st, unrep), "B2': 完全一致は PASS");
        y16[1] = f16_to_f32(static_cast<uint16_t>(f32_to_f16_rne(base) + 1));  // +1 ulp
        st     = b2prime_stat(y32.data(), y16.data(), 3, unrep);
        check(st.mismatch == 1 && st.max_ulp == 1 && judge_b2prime(st, unrep), "B2': +1 ulp は PASS");
        y16[1] = f16_to_f32(static_cast<uint16_t>(f32_to_f16_rne(base) - 1));
        st     = b2prime_stat(y32.data(), y16.data(), 3, unrep);
        check(st.max_ulp == 1 && judge_b2prime(st, unrep), "B2': -1 ulp は PASS");
        y16[1] = f16_to_f32(static_cast<uint16_t>(f32_to_f16_rne(base) + 2));
        st     = b2prime_stat(y32.data(), y16.data(), 3, unrep);
        check(st.max_ulp == 2 && !judge_b2prime(st, unrep), "B2': 2 ulp は FAIL");
        // y32 が FP16 格子の中間付近でも round16(y32) と比べるので、同じ丸めなら一致
        y32[0] = 1.0f + std::ldexp(1.0f, -10) * 0.75f;  // 1 + 2^-10 へ丸まる
        y16[0] = f16_to_f32(static_cast<uint16_t>(f32_to_f16_rne(1.0f) + 1));
        y16[1] = 1.0f;
        y32[1] = 1.0f;
        st     = b2prime_stat(y32.data(), y16.data(), 3, unrep);
        check(st.mismatch == 0 && judge_b2prime(st, unrep), "B2': round16(y32) と同じなら一致");
        // 表現不可能な y_f16out は 0 ulp でも FAIL
        y16[2] = 1.0f + std::ldexp(1.0f, -12);
        y32[2] = y16[2];
        st     = b2prime_stat(y32.data(), y16.data(), 3, unrep);
        check(unrep == 1 && !judge_b2prime(st, unrep), "B2': 表現不可能な値があれば FAIL");
        UlpStat empty;
        check(!judge_b2prime(empty, 0), "B2': 要素 0 件は FAIL");
        check(judge_b2(0.1, 1.0) && !judge_b2(0.5, 1.0), "旧 judge_b2 は残置");
    }
}

std::string write_tmp(const std::filesystem::path& dir, const std::string& name, const std::string& body)
{
    const auto p = dir / name;
    std::ofstream(p, std::ios::binary) << body;
    return p.string();
}

std::string ruler_json(int n_massive, int idx_len)
{
    std::string idx = "[";
    for (int i = 0; i < idx_len; ++i)
    {
        idx += (i ? "," : "") + std::to_string(i);
    }
    idx += "]";
    const std::string gy = R"({"gy_fp32_gate":{"rel_l2":0.01}})";
    std::string       br = R"({"all":{"attn1":)" + gy + R"(,"attn2":)" + gy + R"(,"ff":)" + gy + "}";
    br += R"(,"massive":{"attn1":)" + gy + R"(,"attn2":)" + gy + R"(,"ff":)" + gy + "}}";
    return R"({"constants":{"MASSIVE_FACTOR":32.0},"blocks":[{"block":15,"massive":{"n_massive":)" + std::to_string(n_massive) +
           R"(,"massive_token_idx":)" + idx + R"(},"tfbf16":{"branches":)" + br + R"(,"delta":{"all":{"rel_l2":0.02}}}}],)" +
           R"("manifest":{"dit_temb_f32":{"sha256":"aa"}}})";
}

void test_json()
{
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "dollama_test_anima_block_config";
    fs::create_directories(dir);

    // ruler: massive 添字の全件検査
    const Ruler ok = load_ruler(write_tmp(dir, "ruler_ok.json", ruler_json(3, 3)));
    check(ok.blocks.at(15).massive_idx.size() == 3 && close(ok.blocks.at(15).gy_massive[0], 0.01, 1e-15) && close(ok.blocks.at(15).delta_all, 0.02, 1e-15),
          "ruler 読み込み");
    check(ok.manifest_sha.at("dit_temb_f32") == "aa", "ruler manifest");
    check(throws([&] { load_ruler(write_tmp(dir, "ruler_bad.json", ruler_json(70, 64))); }), "len(idx) != n_massive は例外 ([:64] 切り詰め検出)");

    // slim manifest
    auto slim = [&](const std::string& status, const std::string& phase_field, const std::string& extra)
    {
        return R"({"status":")" + status + R"(",)" + phase_field + extra +
               R"("files":{"block15":{"file":"block15.safetensors","tensors":{"dit_temb_f32":{"sha256":"aa"},"dit_b15_attn1_q_normed_f32":{"sha256":"cc","layout":"B,S,H,Dh"}}}}})";
    };
    const fs::path sd = dir / "slim";
    fs::create_directories(sd);
    write_tmp(sd, "manifest.json", slim("VALID", "", ""));
    const SlimManifest sm = load_slim_manifest(sd.string(), "cond");
    check(sm.blocks.size() == 1 && sm.file.at(15) == "block15.safetensors", "slim 読み込み");
    check(check_ruler_vs_slim(ok, sm).empty(), "ruler / slim の sha 一致");
    check(sm.layout.at(15).at("dit_b15_attn1_q_normed_f32") == "B,S,H,Dh" && sm.layout.at(15).count("dit_temb_f32") == 0, "slim の layout 欄の読み込み");
    check(throws([&] { load_slim_manifest(sd.string(), "uncond"); }), "capture_phase 無しは uncond に不可");
    write_tmp(sd, "manifest.json", slim("INVALID.partial", "", ""));
    check(throws([&] { load_slim_manifest(sd.string(), "cond"); }), "INVALID.* は拒否");
    write_tmp(sd, "manifest.json", slim("VALID", R"("capture_phase":"uncond",)", ""));
    check(throws([&] { load_slim_manifest(sd.string(), "cond"); }) && load_slim_manifest(sd.string(), "uncond").capture_phase == "uncond",
          "capture_phase の一致検査");
    write_tmp(sd, "manifest.json", slim("VALID", "", R"("smoke":true,)"));
    check(throws([&] { load_slim_manifest(sd.string(), "cond"); }), "smoke は拒否");
    write_tmp(sd, "manifest.json", R"({"status":"VALID","files":{"block15":{"file":"b.safetensors","tensors":{"dit_temb_f32":{"sha256":"bb"}}}}})");
    check(!check_ruler_vs_slim(ok, load_slim_manifest(sd.string(), "cond")).empty(), "sha 不一致を検出");

    // N_floor (schema anima_nfloor_v1)
    const std::string nf = R"({"schema":"anima_nfloor_v1","capture_phase":"cond","golden_manifest":{"dit_temb_f32":{"sha256":"aa"}},)"
                           R"("nfloor":{"15":{"attn1":{"scheme_f16out":{"chained":1e-4,"isolated":2e-4}}}},)"
                           R"("nfloor_delta":{"15":{"scheme_f16out":3e-4}}})";
    const NFloor n = load_nfloor(write_tmp(dir, "nf.json", nf), "cond", ok);
    check(close(nfloor_get(n, 15, "f16out", "chained", "attn1"), 1e-4, 1e-18) && close(nfloor_get(n, 15, "f16out", "isolated", "attn1"), 2e-4, 1e-18) &&
              close(nfloor_get(n, 15, "f16out", "chained", "delta"), 3e-4, 1e-18),
          "N_floor 読み込み");
    check(std::isnan(nfloor_get(n, 15, "f32out", "chained", "attn1")), "無い値は NaN (0 として通さない)");
    check(throws([&] { load_nfloor(write_tmp(dir, "nf1.json", nf), "uncond", ok); }), "N_floor の capture_phase 食い違いは例外");
    std::string bad = nf;
    bad.replace(bad.find("anima_nfloor_v1"), 15, "anima_nfloor_v0");
    check(throws([&] { load_nfloor(write_tmp(dir, "nf2.json", bad), "cond", ok); }), "schema 違いは例外");
    std::string bad2 = nf;
    bad2.replace(bad2.find("\"aa\""), 4, "\"zz\"");
    check(throws([&] { load_nfloor(write_tmp(dir, "nf3.json", bad2), "cond", ok); }), "golden sha 不一致は例外");

    // slim ディレクトリの INVALID.* マーカー
    check(find_invalid_markers(sd.string()).empty(), "INVALID マーカー無し");
    write_tmp(sd, "INVALID.partial", "x");
    check(find_invalid_markers(sd.string()).size() == 1, "INVALID.* を検出");
    check(n.blocks.count(15) == 1 && n.blocks.size() == 1, "N_floor の block 集合");

    std::error_code ec;
    fs::remove_all(dir, ec);
}

// ---- RoPE 単体検証の純関数 (事前登録 2 の (1)) ----
void test_rope_check()
{
    // double -> FP16 RNE: float 経路 (f32_to_f16_rne) と、厳密に float で表せる値で一致する
    for (float x : {0.0f, -0.0f, 1.0f, -1.5f, 0.333251953125f, 65504.0f, 6.1035156e-05f, 5.9604645e-08f, 3.0e-05f})
    {
        check(double_to_f16_rne(static_cast<double>(x)) == f32_to_f16_rne(x), "double_to_f16_rne は float 経路と一致 x=" + std::to_string(x));
    }
    // 中点の偶数丸め: 1 + 2^-11 は 1.0 へ・1 + 3*2^-11 は 1 + 2^-9 へ
    check(double_to_f16_rne(1.0 + std::ldexp(1.0, -11)) == 0x3c00, "中点は偶数 (下) へ");
    check(double_to_f16_rne(1.0 + 3.0 * std::ldexp(1.0, -11)) == 0x3c02, "中点は偶数 (上) へ");
    check(double_to_f16_rne(1.0 + std::ldexp(1.0, -11) + std::ldexp(1.0, -40)) == 0x3c01, "中点を僅かに超えれば上へ (float 経由だと潰れる値)");
    check(double_to_f16_rne(65520.0) == 0x7c00 && double_to_f16_rne(65519.0) == 0x7bff, "65520 は inf・65519 は 65504");
    check(double_to_f16_rne(std::ldexp(1.0, -25)) == 0x0000 && double_to_f16_rne(std::ldexp(1.5, -25)) == 0x0001, "副正規の最小側");
    check(double_to_f16_rne(std::ldexp(1023.5, -24)) == 0x0400, "副正規 -> 最小正規数へ繰り上がり (1023.5 は偶数 1024 へ)");
    check(double_to_f16_rne(-2.0) == 0xc000, "負");

    // 小さな入力 H=1, S=2, Dh=4 (half=2)
    const int H = 1, S = 2, Dh = 4;
    const std::vector<float> cs_id(S * Dh, 1.0f), sn_id(S * Dh, 0.0f);
    std::vector<uint16_t>    x(H * S * Dh);
    for (size_t i = 0; i < x.size(); ++i)
    {
        x[i] = f32_to_f16_rne(0.37f * static_cast<float>(i) - 1.1f);
    }
    // 恒等回転 (cos=1, sin=0) で bit 一致
    RopeCheckStat id = rope_check_double(x.data(), x.data(), cs_id.data(), sn_id.data(), H, S, Dh);
    check(id.n == 8 && id.mismatch == 0 && id.max_ulp == 0 && id.n_ge2ulp == 0 && id.pass(), "恒等回転は bit 一致");

    // 既知の角度: s=0 は恒等・s=1 は 90 度 (cos=0, sin=1) -> y_d = -b, y_{d+half} = a
    std::vector<float> cs(S * Dh, 1.0f), sn(S * Dh, 0.0f);
    for (int d = 0; d < Dh; ++d)
    {
        cs[Dh + d] = 0.0f;
        sn[Dh + d] = 1.0f;
    }
    std::vector<uint16_t> y = x;
    for (int d = 0; d < Dh / 2; ++d)
    {
        const uint16_t a = x[Dh + d], b = x[Dh + d + Dh / 2];
        y[Dh + d]            = static_cast<uint16_t>(b ^ 0x8000);  // -b
        y[Dh + d + Dh / 2]   = a;
    }
    check(rope_check_double(x.data(), y.data(), cs.data(), sn.data(), H, S, Dh).mismatch == 0, "90 度回転は手計算 (-b, a) と一致");
    // 30 度 (cos=sqrt3/2・sin=1/2 を float で与える): 手計算を double で別に書いて RNE した値と一致
    {
        const float c = 0.8660254f, sv = 0.5f;
        std::vector<float> c3(S * Dh, c), s3(S * Dh, sv);
        std::vector<uint16_t> z(x.size());
        for (int s = 0; s < S; ++s)
        {
            for (int d = 0; d < Dh / 2; ++d)
            {
                const double a = f16_to_f32(x[s * Dh + d]), b = f16_to_f32(x[s * Dh + d + Dh / 2]);
                z[s * Dh + d]            = double_to_f16_rne(a * static_cast<double>(c) - b * static_cast<double>(sv));
                z[s * Dh + d + Dh / 2]   = double_to_f16_rne(b * static_cast<double>(c) + a * static_cast<double>(sv));
            }
        }
        check(rope_check_double(x.data(), z.data(), c3.data(), s3.data(), H, S, Dh).mismatch == 0, "既知角度 (30 度) は手計算と一致");
        // 1 ulp ずらす -> double 基準の mismatch=1・max_ulp=1 だが、FP32 模擬のどれとも一致しないので FAIL
        std::vector<uint16_t> z1 = z;
        z1[3] = static_cast<uint16_t>(z1[3] + 1);
        const RopeCheckStat s1 = rope_check_double(x.data(), z1.data(), c3.data(), s3.data(), H, S, Dh);
        check(s1.mismatch == 1 && s1.max_ulp == 1 && s1.n_ge2ulp == 0 && s1.n_nomatch == 1 && !s1.pass(), "1 ulp ずらすと n_nomatch=1 (FAIL)");
        std::vector<uint16_t> z2 = z;
        z2[5] = static_cast<uint16_t>(z2[5] + 2);
        const RopeCheckStat s2 = rope_check_double(x.data(), z2.data(), c3.data(), s3.data(), H, S, Dh);
        check(s2.max_ulp == 2 && s2.n_ge2ulp == 1 && s2.n_nomatch == 1 && !s2.pass(), "2 ulp ずらすと n_nomatch=1 (FAIL)");
    }

    // 打ち消しの大きい合成ケース: a*c0 と b*s0 がほぼ等しく y0 が副正規域へ落ちる。非契約・FMA 2 種の FP32 値は PASS・1 ulp16 ずらせば FAIL。
    // double 参照との差が 2 ulp 以上になるケース (n_ge2ulp>=1) でも新基準では PASS することを確かめる。
    {
        bool found_ge2 = false;
        for (int trial = 0; trial < 4000 && !found_ge2; ++trial)
        {
            const float av = 800.0f + 0.5f * static_cast<float>(trial % 200);
            const float bv = 0.75f * av + 0.25f * static_cast<float>(trial / 200);  // a*c と b*s がほぼ打ち消す (積 ~500・結果 ~1e-4 以下)
            const float c  = 0.6000000238f + 1.0e-7f * static_cast<float>(trial);  // float 丸め由来の微小残差を持たせる
            const float sv = 0.7999999523f - 1.3e-7f * static_cast<float>(trial);
            const uint16_t xin[2] = {f32_to_f16_rne(av), f32_to_f16_rne(bv)};  // Dh=2 (half=1)
            const float    fa = f16_to_f32(xin[0]), fb = f16_to_f32(xin[1]);
            const float    cs1[2] = {c, c}, sn1[2] = {sv, sv};
            volatile float pa = fa * c, pb = fb * sv;
            const float    va = pa, vb = pb;
            const float    cands[3] = {va - vb, std::fmaf(fa, c, -vb), std::fmaf(-fb, sv, va)};
            for (int k = 0; k < 3; ++k)
            {
                // y1 側は kernel 出力として FP32 の正しい値のいずれか (ここでは y0 側の 3 通りを検証し y1 は非契約値で固定)
                volatile float p1 = fb * c, p2 = fa * sv;
                const float    w1 = p1, w2 = p2;
                const uint16_t out[2] = {f32_to_f16_rne(cands[k]), f32_to_f16_rne(w1 + w2)};
                const RopeCheckStat st = rope_check_double(xin, out, cs1, sn1, 1, 1, 2);
                check(st.n == 2 && st.n_nomatch == 0 && st.pass(), "FP32 の正しい値 (非契約 / FMA) は PASS");
                if (st.n_ge2ulp >= 1)
                {
                    found_ge2 = true;  // double 基準なら FAIL になる組でも新基準は PASS
                }
                uint16_t bad[2] = {out[0], out[1]};
                bad[0]          = static_cast<uint16_t>(bad[0] + 1);
                // 3 通りのどれとも一致しない値になる場合のみ FAIL を要求する (隣の候補と偶然一致する場合を除く)
                if (bad[0] != f32_to_f16_rne(cands[0]) && bad[0] != f32_to_f16_rne(cands[1]) && bad[0] != f32_to_f16_rne(cands[2]))
                {
                    check(!rope_check_double(xin, bad, cs1, sn1, 1, 1, 2).pass(), "1 ulp16 ずらすと FAIL");
                }
            }
        }
        check(found_ge2, "double 基準なら n_ge2ulp>=1 になる打ち消しケースが見つかる (新基準では PASS)");
    }
}

}  // namespace

int main()
{
    test_config();
    test_metrics();
    test_ulp();
    test_sha256();
    test_judges();
    test_rprime();
    test_rope_check();
    test_json();
    if (g_fail == 0)
    {
        std::cout << "[test_anima_block_config] RESULT PASS\n";
        return 0;
    }
    std::cout << "[test_anima_block_config] RESULT FAIL (" << g_fail << ")\n";
    return 1;
}
