// Anima DiT block の C++ parity ハーネス (Anima A2-2 / H1)。CUDA 有効ビルドのみ。
//
// 計画: C:\Users\...\.claude\plans\linear-wibbling-giraffe.md の H1 節 (ゲート A / M / B1 / B2 / R・閾値は固定)。
// 範囲: block {0,15,25,27} x {cond, uncond} x {chained, isolated} x {f32out, f16out} = 32 組。B=1・step0・teacher-forced。
//
// 入力 (環境変数。全部未設定なら SKIP (exit 0)・一部だけなら FAIL):
//   DOLLAMA_ANIMA_WEIGHTS  anima-base-v1.0.safetensors
//   DOLLAMA_ANIMA_SLIM     cond の slim ディレクトリ (manifest.json と block{N}.safetensors)
//   DOLLAMA_ANIMA_SLIM_U   uncond の slim ディレクトリ
//   DOLLAMA_ANIMA_RULER    cond の ruler.json (P1)
//   DOLLAMA_ANIMA_RULER_U  uncond の ruler.json
//   DOLLAMA_ANIMA_NFLOOR   cond の N_floor json (schema anima_nfloor_v1)
//   DOLLAMA_ANIMA_NFLOOR_U uncond の N_floor json
// 注意: DOLLAMA_ANIMA_WEIGHTS は test_anima_weights / test_anima_bf16 と共有。meson test を全件実行するときも、
//   env 7 本をすべて設定するか、すべて外す (WEIGHTS だけ設定すると本テストは「一部だけ設定」で FAIL する)。
// DOLLAMA_ANIMA_BRANCH_OUT が設定されていたら FAIL (本テストは config を明示して両設定を回す)。
//
// 結果行 (入力不正・読み込み失敗・例外でも、未実行の組は FAIL 行として出してから終了する): [A22] b{N} {cond|uncond} {chained|iso} {f32out|f16out} PASS|HOLD|FAIL ... を 32 組すべてで必ず出す。
// 終了コード: 0 = 全 PASS (または SKIP) / 1 = FAIL あり / 2 = HOLD のみ (止めて報告・閾値は緩めない)。
#include "infer/anima_block.hpp"
#include "infer/anima_weights.hpp"
#include "io/bf16.hpp"
#include "io/safetensors.hpp"
#include "tests/anima_parity_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace dollama;
using namespace dollama::anima_parity;

namespace
{

constexpr int kS  = 4096;
constexpr int kC  = 2048;
constexpr int kH  = 16;
constexpr int kDh = 128;

const char* const kEnvNames[7] = {"DOLLAMA_ANIMA_WEIGHTS", "DOLLAMA_ANIMA_SLIM",   "DOLLAMA_ANIMA_SLIM_U", "DOLLAMA_ANIMA_RULER",
                                  "DOLLAMA_ANIMA_RULER_U", "DOLLAMA_ANIMA_NFLOOR", "DOLLAMA_ANIMA_NFLOOR_U"};

const char* const kSchemes[2] = {"f32out", "f16out"};

struct Phase
{
    std::string  name;  // cond | uncond
    Ruler        ruler;
    SlimManifest slim;
    NFloor       nfloor;
};

// 1 回の C++ 実行 (scheme x input) から残すもの。
struct CppRun
{
    std::vector<float>    y[3];
    std::vector<float>    mod_m[3];
    std::vector<uint16_t> q_roped, k_roped;  // attn1 の RoPE 後 q / k
    std::vector<float>    out;               // chained のみ
    double                pv_rel[2] = {-1, -1};  // 表示のみ: attn1 / attn2 の pv の対 golden rel_l2
};

// 1 block ぶんの golden / sim (slim から)。
struct BlockData
{
    std::vector<float> in, ctx, emb, temb, rcos, rsin, out_gold;
    std::vector<float> gate[3], y_gold[3], iso_in[3], sim_m[3];
    std::vector<float> pv_gold[2];
    struct SimScheme
    {
        std::vector<float> y_chain[3], y_iso[3], out, q_roped, k_roped;
    } sim[2];  // kSchemes の順
};

std::string gkey(int b, const std::string& k)
{
    return "dit_b" + std::to_string(b) + "_" + k + "_f32";
}

BlockData load_block(const Phase& ph, int b)
{
    auto it = ph.slim.file.find(b);
    if (it == ph.slim.file.end())
    {
        throw std::runtime_error("slim に block" + std::to_string(b) + " が無い");
    }
    SafeTensors      st(path_join(ph.slim.dir, it->second));
    // slim が manifest と同じ run のものか、golden_extract 層・golden_derived 層・sim_derived 層の数本で sha256 照合する。
    {
        const auto& exp = ph.slim.tensor_sha.at(b);
        for (const char* n : {"in_hidden", "in_ctx", "out", "attn1_out", "ff_out"})
        {
            verify_tensor_sha(st, gkey(b, n), exp);
        }
        for (const char* n : {"sim_fp32_mod1_m", "iso_in_ff", "sim_scheme_f32out_out", "sim_scheme_f16out_out", "sim_scheme_f32out_attn1_q_roped"})
        {
            verify_tensor_sha(st, n, exp);
        }
    }
    const size_t     SC = static_cast<size_t>(kS) * kC;
    BlockData        d;
    d.in       = load_f32(st, gkey(b, "in_hidden"), SC);
    d.ctx      = load_f32(st, gkey(b, "in_ctx"), static_cast<size_t>(512) * 1024);
    d.out_gold = load_f32(st, gkey(b, "out"), SC);
    d.emb      = load_f32(st, "dit_embedded_timestep_f32", kC);
    d.temb     = load_f32(st, "dit_temb_f32", static_cast<size_t>(3) * kC);
    d.rcos     = load_f32(st, "dit_rope_cos_f32", static_cast<size_t>(kS) * kDh);
    d.rsin     = load_f32(st, "dit_rope_sin_f32", static_cast<size_t>(kS) * kDh);
    static const char* const iso_names[3] = {"iso_in_attn1", "iso_in_attn2", "iso_in_ff"};
    for (int i = 0; i < 3; ++i)
    {
        const std::string n = kBranchNames[i];
        d.gate[i]   = load_f32(st, gkey(b, "norm" + std::to_string(i + 1) + "_gate"), kC);
        d.y_gold[i] = load_f32(st, gkey(b, n + "_out"), SC);
        d.iso_in[i] = load_f32(st, iso_names[i], SC);
        d.sim_m[i]  = load_f32(st, "sim_fp32_mod" + std::to_string(i + 1) + "_m", static_cast<size_t>(3) * kC);
    }
    d.pv_gold[0] = load_f32(st, gkey(b, "attn1_pv"), SC);
    d.pv_gold[1] = load_f32(st, gkey(b, "attn2_pv"), SC);
    for (int s = 0; s < 2; ++s)
    {
        const std::string pre = std::string("sim_scheme_") + kSchemes[s] + "_";
        for (int i = 0; i < 3; ++i)
        {
            d.sim[s].y_chain[i] = load_f32(st, pre + kBranchNames[i] + "_out", SC);
            d.sim[s].y_iso[i]   = load_f32(st, pre + "iso_" + kBranchNames[i] + "_out", SC);
        }
        d.sim[s].out      = load_f32(st, pre + "out", SC);
        d.sim[s].q_roped  = load_f32(st, pre + "attn1_q_roped", static_cast<size_t>(kH) * kS * kDh);
        d.sim[s].k_roped  = load_f32(st, pre + "attn1_k_roped", static_cast<size_t>(kH) * kS * kDh);
    }
    return d;
}

// 1 scheme の C++ 実行 (chained 1 回 + isolated 3 枝)。
void run_cpp(const AnimaWeights& w, const BlockData& d, int block, BranchOut bo, CppRun& chained, CppRun& iso)
{
    AnimaBlockConfig cfg;
    cfg.branch_out = bo;  // env は読まない (明示)
    AnimaBlock blk(w, cfg);

    AnimaBlockCond cond;
    cond.embedded_timestep = d.emb.data();
    cond.temb              = d.temb.data();
    cond.ctx               = d.ctx.data();
    cond.rope_cos          = d.rcos.data();
    cond.rope_sin          = d.rsin.data();

    const size_t SC = static_cast<size_t>(kS) * kC;
    float*       d_x = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_x), SC * sizeof(float)) != cudaSuccess)
    {
        throw std::runtime_error("cudaMalloc(d_x) に失敗");
    }
    struct Guard
    {
        float* p;
        ~Guard() { cudaFree(p); }
    } guard{d_x};

    auto put = [&](const std::vector<float>& host)
    {
        if (cudaMemcpy(d_x, host.data(), SC * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        {
            throw std::runtime_error("cudaMemcpy(d_x) に失敗");
        }
    };

    // chained
    {
        put(d.in);
        AnimaBlockTaps taps;
        blk.run(block, cond, d_x, &taps);
        for (int i = 0; i < 3; ++i)
        {
            chained.y[i]     = std::move(taps.br[i].y);
            chained.mod_m[i] = std::move(taps.br[i].mod_m);
        }
        chained.q_roped = std::move(taps.br[0].q_roped);
        chained.k_roped = std::move(taps.br[0].k_roped);
        chained.out     = std::move(taps.out);
        for (int a = 0; a < 2; ++a)
        {
            chained.pv_rel[a] = measure<float, float>(nullptr, taps.br[a].pv.data(), d.pv_gold[a].data(), kS, kC, RowSel::all_rows(kS)).rel_l2;
        }
    }
    // isolated: 枝ごとに golden から作った入力で始める
    for (int i = 0; i < 3; ++i)
    {
        put(d.iso_in[i]);
        AnimaBlockTaps taps;
        blk.run_branch(block, static_cast<AnimaBranch>(i), cond, d_x, &taps);
        iso.y[i]     = std::move(taps.br[i].y);
        iso.mod_m[i] = std::move(taps.br[i].mod_m);
        if (i == 0)
        {
            iso.q_roped = std::move(taps.br[0].q_roped);
            iso.k_roped = std::move(taps.br[0].k_roped);
        }
        if (i < 2)
        {
            iso.pv_rel[i] = measure<float, float>(nullptr, taps.br[i].pv.data(), d.pv_gold[i].data(), kS, kC, RowSel::all_rows(kS)).rel_l2;
        }
    }
}

std::string fnum(double x)
{
    return fmt_e(x);
}

// 1 組 (scheme s x input) の判定。other = 他方式 (B2 用)。
ComboResult judge_combo(const Phase& ph, int b, const BlockData& d, const RulerBlock& rb, int s, bool chained, const CppRun (&runs)[2][2])
{
    // runs[scheme][0 = chained / 1 = iso]
    const std::string scheme = kSchemes[s];
    const std::string nf_in  = chained ? "chained" : "isolated";
    const int         ci     = chained ? 0 : 1;
    const int         o      = 1 - s;
    const CppRun&     cr     = runs[s][ci];

    ComboResult r;
    r.block  = b;
    r.phase  = ph.name;
    r.input  = chained ? "chained" : "iso";
    r.scheme = scheme;

    const size_t SC  = static_cast<size_t>(kS) * kC;
    const RowSel all = RowSel::all_rows(kS);
    RowSel       msel = all;
    if (rb.n_massive > 0)
    {
        msel = RowSel::only(rb.massive_idx, kS);
    }

    for (int i = 0; i < 3; ++i)
    {
        const std::string n = kBranchNames[i];
        const float*      g = d.gate[i].data();
        const float*      yc  = cr.y[i].data();
        const float*      ysm = (chained ? d.sim[s].y_chain[i] : d.sim[s].y_iso[i]).data();
        const float*      yso = (chained ? d.sim[o].y_chain[i] : d.sim[o].y_iso[i]).data();
        const float*      yg  = d.y_gold[i].data();

        // 非有限
        if (count_nonfinite(yc, SC) != 0)
        {
            r.add(Verdict::Fail, "nonfinite(" + n + ")");
            continue;
        }

        // ---- ゲート A ----
        const Metric ma = measure<float, float>(g, yc, yg, kS, kC, all);
        if (!judge_a(ma.rel_l2, rb.gy_all[i]))
        {
            r.add(Verdict::Fail, "A(" + n + " " + fnum(ma.rel_l2) + ">" + fnum(rb.gy_all[i]) + ")");
        }
        std::string line = n + "[A=" + fnum(ma.rel_l2) + "/" + fnum(rb.gy_all[i]);
        if (rb.n_massive > 0)
        {
            const Metric mm = measure<float, float>(g, yc, yg, kS, kC, msel);
            if (!judge_a(mm.rel_l2, rb.gy_massive[i]))
            {
                r.add(Verdict::Fail, "A.massive(" + n + " " + fnum(mm.rel_l2) + ">" + fnum(rb.gy_massive[i]) + ")");
            }
            line += " massive=" + fnum(mm.rel_l2) + "/" + fnum(rb.gy_massive[i]);
        }

        // ---- ゲート M (m と gate chunk) ----
        {
            const Metric mm = measure<float, float>(nullptr, cr.mod_m[i].data(), d.sim_m[i].data(), 1, static_cast<int64_t>(3) * kC, RowSel::all_rows(1));
            const Metric mg = measure<float, float>(nullptr, cr.mod_m[i].data() + 2 * kC, g, 1, kC, RowSel::all_rows(1));
            if (!(mm.rel_l2 <= kGateMTol))
            {
                r.add(Verdict::Fail, "M.m(" + n + " " + fnum(mm.rel_l2) + ")");
            }
            if (!(mg.rel_l2 <= kGateMTol))
            {
                r.add(Verdict::Fail, "M.gate(" + n + " " + fnum(mg.rel_l2) + ")");
            }
            line += " M=" + fnum(mm.rel_l2) + "/" + fnum(mg.rel_l2);
        }

        // ---- ゲート B1 (gate (x) y・C++ vs 同方式の模擬) ----
        {
            const Metric cs  = measure<float, float>(g, yc, ysm, kS, kC, all);
            const Metric sg  = measure<float, float>(g, ysm, yg, kS, kC, all);
            const double nfl = nfloor_get(ph.nfloor, b, scheme, nf_in, n);
            if (!std::isfinite(nfl))
            {
                r.add(Verdict::Fail, "B1.nfloor_missing(" + n + ")");
            }
            else
            {
                const double lim = b1_limit(sg.rel_l2, nfl);
                const Verdict v  = judge_b1(cs.rel_l2, lim, ma.rel_l2, rb.gy_all[i]);
                r.add(v, "B1(" + n + " " + fnum(cs.rel_l2) + ">" + fnum(lim) + ")");
                line += " B1=" + fnum(cs.rel_l2) + "/" + fnum(lim);
            }

            // ---- ゲート B2 (配線の識別) ----
            const double nfl_o = nfloor_get(ph.nfloor, b, kSchemes[o], nf_in, n);
            const Metric ff    = measure<float, float>(g, ysm, yso, kS, kC, all);  // 模擬 同方式 vs 他方式
            if (!std::isfinite(nfl) || !std::isfinite(nfl_o))
            {
                r.add(Verdict::Fail, "B2.nfloor_missing(" + n + ")");
            }
            else if (b2_applicable(ff.rel_l2, std::max(nfl, nfl_o)))
            {
                const Metric c_o = measure<float, float>(g, yc, yso, kS, kC, all);  // C++ vs 他方式の模擬
                const bool   ok  = judge_b2(cs.rel_l2, c_o.rel_l2);
                if (!ok)
                {
                    r.add(Verdict::Fail, "B2(" + n + " same=" + fnum(cs.rel_l2) + " other=" + fnum(c_o.rel_l2) + ")");
                }
                line += " B2=" + fnum(cs.rel_l2) + "<0.5*" + fnum(c_o.rel_l2);
            }
            else
            {
                line += " B2=n/a";
            }
        }

        // ---- 表示のみ: gy_own_gate (C++ の gate) ・ cos ・ pv ----
        {
            double num = 0, den = 0;
            const float* gc = cr.mod_m[i].data() + 2 * kC;
            for (int sx = 0; sx < kS; ++sx)
            {
                for (int c = 0; c < kC; ++c)
                {
                    const size_t k  = static_cast<size_t>(sx) * kC + c;
                    const double x  = static_cast<double>(gc[c]) * yc[k];
                    const double rf = static_cast<double>(g[c]) * yg[k];
                    num += (x - rf) * (x - rf);
                    den += rf * rf;
                }
            }
            line += " own=" + fnum(den > 0 ? std::sqrt(num / den) : 0.0) + " cos=" + fnum(ma.cos);
            if (i < 2)
            {
                line += " pv=" + fnum(cr.pv_rel[i]);
            }
        }
        r.info.push_back(line + "]");
    }

    // ---- ゲート B1 (chained の block delta) ----
    if (chained)
    {
        if (count_nonfinite(cr.out.data(), SC) != 0)
        {
            r.add(Verdict::Fail, "nonfinite(out)");
        }
        else
        {
            const Metric cs  = measure_delta(d.in.data(), cr.out.data(), d.sim[s].out.data(), SC);
            const Metric sg  = measure_delta(d.in.data(), d.sim[s].out.data(), d.out_gold.data(), SC);
            const Metric cg  = measure_delta(d.in.data(), cr.out.data(), d.out_gold.data(), SC);
            const double nfl = nfloor_get(ph.nfloor, b, scheme, "chained", "delta");
            if (!std::isfinite(nfl) || !std::isfinite(rb.delta_all))
            {
                r.add(Verdict::Fail, "B1.delta_ref_missing");
            }
            else
            {
                const double  lim = b1_limit(sg.rel_l2, nfl);
                const Verdict v   = judge_b1(cs.rel_l2, lim, cg.rel_l2, rb.delta_all);
                r.add(v, "B1.delta(" + fnum(cs.rel_l2) + ">" + fnum(lim) + ")");
                r.info.push_back("delta[B1=" + fnum(cs.rel_l2) + "/" + fnum(lim) + " vs_golden=" + fnum(cg.rel_l2) + "/" + fnum(rb.delta_all) + "]");
            }
        }
    }

    // ---- ゲート R (RoPE 後 q / k) ----
    {
        const size_t n  = static_cast<size_t>(kH) * kS * kDh;
        const UlpStat uq = compare_half(cr.q_roped.data(), d.sim[s].q_roped.data(), n, f32_to_f16_rne);
        const UlpStat uk = compare_half(cr.k_roped.data(), d.sim[s].k_roped.data(), n, f32_to_f16_rne);
        if (!judge_r(uq))
        {
            r.add(Verdict::Fail, "R.q(mismatch=" + fnum(uq.frac()) + " max_ulp=" + std::to_string(uq.max_ulp) + ")");
        }
        if (!judge_r(uk))
        {
            r.add(Verdict::Fail, "R.k(mismatch=" + fnum(uk.frac()) + " max_ulp=" + std::to_string(uk.max_ulp) + ")");
        }
        r.info.push_back("R[q=" + fnum(uq.frac()) + "/" + std::to_string(uq.max_ulp) + "ulp k=" + fnum(uk.frac()) + "/" + std::to_string(uk.max_ulp) + "ulp]");
    }
    return r;
}

}  // namespace

int main()
{
    // ---- 入力の有無 ----
    int         n_set = 0;
    std::string vals[7];
    for (int i = 0; i < 7; ++i)
    {
        const char* e = std::getenv(kEnvNames[i]);
        if (e && *e)
        {
            vals[i] = e;
            ++n_set;
        }
    }
    if (n_set == 0)
    {
        std::cout << "[A22] SKIP (env 7 本が全部未設定: parity 未実施)\n";
        return 0;
    }

    int                   n_pass = 0, n_hold = 0, n_fail = 0, n_total = 0;
    std::set<std::string> emitted;
    auto                  emit = [&](const ComboResult& r)
    {
        const std::string key = r.phase + "/" + std::to_string(r.block) + "/" + r.input + "/" + r.scheme;
        if (!emitted.insert(key).second)
        {
            return;  // 同じ組の行は 1 度だけ
        }
        std::cout << format_result_line(r) << std::endl;
        ++n_total;
        (r.verdict == Verdict::Pass ? n_pass : r.verdict == Verdict::Hold ? n_hold : n_fail)++;
    };
    // 指定の (phase, block) のうち未出力の組を FAIL 行として出す。block < 0 なら期待 block 全部。
    auto fail_rows = [&](const std::string& phase, int block, const std::string& why)
    {
        for (int b : expected_blocks())
        {
            if (block >= 0 && b != block)
            {
                continue;
            }
            for (int s = 0; s < 2; ++s)
            {
                for (int c = 0; c < 2; ++c)
                {
                    ComboResult r;
                    r.block  = b;
                    r.phase  = phase;
                    r.input  = c == 0 ? "chained" : "iso";
                    r.scheme = kSchemes[s];
                    r.add(Verdict::Fail, why);
                    emit(r);
                }
            }
        }
    };
    auto finish = [&]() -> int
    {
        if (n_total != 32)
        {
            std::cout << "[A22] FAIL: 結果行が 32 組でない (" << n_total << ")\n";
            ++n_fail;
        }
        std::cout << "[A22] SUMMARY combos=" << n_total << " pass=" << n_pass << " hold=" << n_hold << " fail=" << n_fail << "\n";
        if (n_fail > 0)
        {
            return 1;
        }
        return n_hold > 0 ? 2 : 0;
    };
    auto abort_all = [&](const std::string& why) -> int
    {
        std::cout << "[A22] FAIL: " << why << "\n";
        fail_rows("cond", -1, "not_run:" + why);
        fail_rows("uncond", -1, "not_run:" + why);
        return finish();
    };

    if (n_set != 7)
    {
        std::string why = "env が一部だけ設定されている (" + std::to_string(n_set) + "/7)。未設定:";
        for (int i = 0; i < 7; ++i)
        {
            if (vals[i].empty())
            {
                why += std::string(" ") + kEnvNames[i];
            }
        }
        return abort_all(why);
    }
    if (const char* bo = std::getenv("DOLLAMA_ANIMA_BRANCH_OUT"))
    {
        return abort_all(std::string("DOLLAMA_ANIMA_BRANCH_OUT が設定されている: ") + bo + " (本テストは両設定を明示して回すため未設定で実行する)");
    }

    // ---- 入力の読み込みと整合検査 ----
    Phase                    phases[2];
    std::vector<std::string> setup_errors;
    auto                     block_set_check = [&](const char* who, const std::string& ph, const std::set<int>& got)
    {
        if (got != expected_blocks())
        {
            std::string t;
            for (int b : got)
            {
                t += std::to_string(b) + ",";
            }
            setup_errors.push_back(ph + ": " + who + " の block 集合が期待 {0,15,25,27} と違う {" + t + "}");
        }
    };
    try
    {
        const char* const names[2] = {"cond", "uncond"};
        for (int p = 0; p < 2; ++p)
        {
            phases[p].name   = names[p];
            phases[p].ruler  = load_ruler(vals[p == 0 ? 3 : 4]);
            phases[p].slim   = load_slim_manifest(vals[p == 0 ? 1 : 2], names[p]);
            phases[p].nfloor = load_nfloor(vals[p == 0 ? 5 : 6], names[p], phases[p].ruler);
            for (const auto& e : check_ruler_vs_slim(phases[p].ruler, phases[p].slim))
            {
                setup_errors.push_back(std::string(names[p]) + ": " + e);
            }
            std::set<int> rb, sb;
            for (const auto& kv : phases[p].ruler.blocks)
            {
                rb.insert(kv.first);
            }
            for (int b : phases[p].slim.blocks)
            {
                sb.insert(b);
            }
            block_set_check("ruler", names[p], rb);
            block_set_check("slim", names[p], sb);
            block_set_check("n_floor", names[p], phases[p].nfloor.blocks);
            for (const auto& m : find_invalid_markers(phases[p].slim.dir))
            {
                setup_errors.push_back(std::string(names[p]) + ": slim ディレクトリに " + m + " がある (壊れた slim)");
            }
        }
    }
    catch (const std::exception& e)
    {
        return abort_all(std::string("入力の読み込みに失敗: ") + e.what());
    }
    if (!setup_errors.empty())
    {
        std::string why;
        for (const auto& e : setup_errors)
        {
            why += e + " / ";
        }
        return abort_all("入力の整合検査に失敗: " + why);
    }

    std::unique_ptr<AnimaWeights> weights;
    try
    {
        weights = std::make_unique<AnimaWeights>(AnimaWeights::load(vals[0]));
        std::cout << "[A22] weights loaded: f16=" << weights->bytes_f16() << " f32=" << weights->bytes_f32() << " bytes\n";
    }
    catch (const std::exception& e)
    {
        return abort_all(std::string("重みの読み込みに失敗: ") + e.what());
    }

    for (int p = 0; p < 2; ++p)
    {
        const Phase& ph = phases[p];
        for (const auto& kv : ph.ruler.blocks)
        {
            const int         b  = kv.first;
            const RulerBlock& rb = kv.second;
            try
            {
                BlockData d = load_block(ph, b);
                // massive 添字を FP32 in_hidden から再計算して ruler と突き合わせる (定義: massive_mask)。
                if (massive_rows(d.in.data(), kS, kC, ph.ruler.massive_factor) != rb.massive_idx)
                {
                    throw std::runtime_error("massive 添字が ruler と in_hidden から再計算した値で違う");
                }
                CppRun runs[2][2];  // [scheme][chained / iso]
                for (int s = 0; s < 2; ++s)
                {
                    run_cpp(*weights, d, b, s == 0 ? BranchOut::F32 : BranchOut::F16, runs[s][0], runs[s][1]);
                }
                // 判定は全部計算してから出す (途中の例外で一部だけ出る重複を避ける)。
                std::vector<ComboResult> rows;
                for (int s = 0; s < 2; ++s)
                {
                    rows.push_back(judge_combo(ph, b, d, rb, s, true, runs));
                    rows.push_back(judge_combo(ph, b, d, rb, s, false, runs));
                }
                for (const auto& r : rows)
                {
                    emit(r);
                }
            }
            catch (const std::exception& e)
            {
                fail_rows(ph.name, b, std::string("exception: ") + e.what());
            }
        }
    }
    return finish();
}
