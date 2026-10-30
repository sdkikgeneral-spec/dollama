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
               R"("files":{"block15":{"file":"block15.safetensors","tensors":{"dit_temb_f32":{"sha256":"aa"}}}}})";
    };
    const fs::path sd = dir / "slim";
    fs::create_directories(sd);
    write_tmp(sd, "manifest.json", slim("VALID", "", ""));
    const SlimManifest sm = load_slim_manifest(sd.string(), "cond");
    check(sm.blocks.size() == 1 && sm.file.at(15) == "block15.safetensors", "slim 読み込み");
    check(check_ruler_vs_slim(ok, sm).empty(), "ruler / slim の sha 一致");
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

}  // namespace

int main()
{
    test_config();
    test_metrics();
    test_ulp();
    test_sha256();
    test_judges();
    test_json();
    if (g_fail == 0)
    {
        std::cout << "[test_anima_block_config] RESULT PASS\n";
        return 0;
    }
    std::cout << "[test_anima_block_config] RESULT FAIL (" << g_fail << ")\n";
    return 1;
}
