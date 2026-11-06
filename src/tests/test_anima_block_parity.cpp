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
// 終了コード: 0 = 全 PASS (または SKIP) / 1 = FAIL あり / 2 = HOLD のみ、または [A22-RRR] の前提不成立 (止めて報告・閾値は緩めない)。
//
// 2026-11-06 決裁 D1〜D4 による再定義 (A / M / B1 の閾値・判定は不変):
//   R'  : attn1 の RoPE 後 q/k を r (模擬の回転ペアの大きさで正規化した差) で判定。PREMISE=PASS / MID=HOLD / IMPL=FAIL。旧 R は [info] 表示のみ。
//   B2' : 同じ iso 入力で round16_RNE(y_f32out) vs y_f16out (最大 <= 1 ulp かつ表現可能)。旧 B2 は [info] 表示のみ。
//   [A22-RRR]: cuBLAS reduced-precision reduction の切り分け (attn1 前半を公開 launch 関数で組み直し・射程は射影 GEMM のみ 4 変種)。表示のみ。
//   [A22-GOLD]: golden RoPE 表の関係 assert と、golden の q/k_normed を FP32 で回転した参照に対する rel_l2 (値のみ)。
//   [A22-ROPE]: RoPE 単体の独立検証 (事前登録 2 の (1))。(a) の RoPE 直前 q/k_normed をホスト double で回転 -> RNE -> kernel 出力と比較。FP32 模擬 3 通り (非契約 / FMA 2 種) のどれかと全要素 bit 一致で PASS (double 参照との差は info)・FAIL は 4 組の [A22] 行へ反映。
//   DOLLAMA_A22_DUMP_DIR 設定時のみ生ダンプ (.bin + index.json)。未設定なら一切書かない。既存ファイルがあれば上書きせず FAIL。
#include "infer/anima_block.hpp"
#include "infer/anima_weights.hpp"
#include "io/bf16.hpp"
#include "io/safetensors.hpp"
#include "kernels/dit_misc.cuh"
#include "kernels/gemm.cuh"
#include "kernels/ln_modulate.cuh"
#include "kernels/rms_norm_rows.cuh"
#include "kernels/rope_apply.cuh"
#include "tests/anima_parity_common.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <utility>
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
    std::vector<uint16_t> q_roped, k_roped;  // attn1 の RoPE 後 q / k (FP16 ビット列 [H,S,Dh])
    std::vector<float>    out;               // chained のみ
    double                pv_rel[2] = {-1, -1};  // 表示のみ: attn1 / attn2 の pv の対 golden rel_l2
};

// 1 block ぶんの golden / sim (slim から)。
struct BlockData
{
    std::vector<float> in, ctx, emb, temb, rcos, rsin, out_gold;
    std::vector<float> gate[3], y_gold[3], iso_in[3], sim_m[3];
    std::vector<float> gold_qn, gold_kn;  // golden attn1_{q,k}_normed_f32 を [H,S,Dh] に揃えたもの (取れなければ空・理由は gold_err)
    std::string        gold_err;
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
    // golden の q/k_normed (対 golden 物差し用)。layout は slim manifest の欄に従う。取れなくても他の読み込みは続け、理由を残す。
    try
    {
        const size_t n = static_cast<size_t>(kH) * kS * kDh;
        for (int qk = 0; qk < 2; ++qk)
        {
            const std::string nm = gkey(b, qk == 0 ? "attn1_q_normed" : "attn1_k_normed");
            verify_tensor_sha(st, nm, ph.slim.tensor_sha.at(b));
            auto lb = ph.slim.layout.find(b);
            if (lb == ph.slim.layout.end() || lb->second.find(nm) == lb->second.end())
            {
                throw std::runtime_error("manifest に layout が無い: " + nm);
            }
            const HeadLayout lay = parse_head_layout(lb->second.at(nm));
            if (lay == HeadLayout::Unknown)
            {
                throw std::runtime_error("layout を解釈できない ('" + lb->second.at(nm) + "'): " + nm);
            }
            const auto& shp = st.shape(nm);
            const bool  ok  = shp.size() == 4 && shp[0] == 1 &&
                             (lay == HeadLayout::BHSD ? (shp[1] == size_t(kH) && shp[2] == size_t(kS)) : (shp[1] == size_t(kS) && shp[2] == size_t(kH))) && shp[3] == size_t(kDh);
            if (!ok)
            {
                throw std::runtime_error("shape が layout と合わない: " + nm);
            }
            std::vector<float> raw = load_f32(st, nm, n);
            if (lay == HeadLayout::BSHD)
            {
                std::vector<float> t(n);
                for (int sx = 0; sx < kS; ++sx)
                {
                    for (int h = 0; h < kH; ++h)
                    {
                        std::memcpy(&t[(static_cast<size_t>(h) * kS + sx) * kDh], &raw[(static_cast<size_t>(sx) * kH + h) * kDh], kDh * sizeof(float));
                    }
                }
                raw.swap(t);
            }
            (qk == 0 ? d.gold_qn : d.gold_kn) = std::move(raw);
        }
    }
    catch (const std::exception& e)
    {
        d.gold_qn.clear();
        d.gold_kn.clear();
        d.gold_err = e.what();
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

std::string combo_tag(const ComboResult& r)
{
    return "b" + std::to_string(r.block) + " " + r.phase + " " + r.input + " " + r.scheme;
}

// 1 組 (scheme s x input) の判定。other = 他方式 (旧 B2 の [info] 用)。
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
                // 旧 B2 は合否から外した (D2)。N_floor の欠損は B1 側で FAIL になる。
                r.sub_lines.push_back("[info] " + combo_tag(r) + " B2(old," + n + ")=nfloor_missing");
            }
            else if (b2_applicable(ff.rel_l2, std::max(nfl, nfl_o)))
            {
                const Metric c_o = measure<float, float>(g, yc, yso, kS, kC, all);  // C++ vs 他方式の模擬
                const bool   ok  = judge_b2(cs.rel_l2, c_o.rel_l2);  // 旧 B2 (D2 で合否から降格・[info] のみ)
                r.sub_lines.push_back("[info] " + combo_tag(r) + " B2(old," + n + ")=" + (ok ? "ok" : "ng") + " same=" + fnum(cs.rel_l2) +
                                      " other=" + fnum(c_o.rel_l2));
            }
            else
            {
                r.sub_lines.push_back("[info] " + combo_tag(r) + " B2(old," + n + ")=n/a");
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

    // ---- 旧ゲート R (D1 で合否から降格・[info] のみ。R' は shared_gates 側) ----
    {
        const size_t n  = static_cast<size_t>(kH) * kS * kDh;
        const UlpStat uq = compare_half(cr.q_roped.data(), d.sim[s].q_roped.data(), n, f32_to_f16_rne);
        const UlpStat uk = compare_half(cr.k_roped.data(), d.sim[s].k_roped.data(), n, f32_to_f16_rne);
        r.sub_lines.push_back("[info] " + combo_tag(r) + " R(old) q=" + fnum(uq.frac()) + "/" + std::to_string(uq.max_ulp) + "ulp k=" + fnum(uk.frac()) +
                              "/" + std::to_string(uk.max_ulp) + "ulp (旧判定: " + (judge_r(uq) && judge_r(uk) ? "ok" : "ng") + ")");
    }
    return r;
}

// ----------------------------------------------------------------
// 生ダンプ (env DOLLAMA_A22_DUMP_DIR 設定時のみ)。little-endian 生 .bin + index.json (name / dtype / shape / sha256)。
// 既存ファイルは上書きせず errors に積む (main が FAIL にする)。未設定なら一切書かない。
// ----------------------------------------------------------------
struct Dumper
{
    bool                     enabled = false;
    std::filesystem::path    dir;
    nlohmann::json           entries = nlohmann::json::array();
    uint64_t                 bytes   = 0;
    uint64_t                 estimate = 0;
    std::vector<std::string> errors;

    // 見積り: (block,phase) 8 組 x {q,k} x (C++ + 変種 a-d の 5 本 + q/k_normed (a) 1 本) の FP16 [H,S,Dh] + 32 組 x 3 枝の y (FP32 [S,C])。
    static uint64_t estimate_bytes()
    {
        const uint64_t roped = static_cast<uint64_t>(kH) * kS * kDh * 2;
        const uint64_t y     = static_cast<uint64_t>(kS) * kC * 4;
        return 8ull * 2ull * 6ull * roped + 32ull * 3ull * y;
    }

    // 初期化。失敗 (既存 index.json・作れない) は例外。
    void init(const std::string& d)
    {
        const uint16_t one = 1;
        if (*reinterpret_cast<const uint8_t*>(&one) != 1)
        {
            throw std::runtime_error("ダンプはリトルエンディアン前提 (このホストはビッグエンディアン)");
        }
        dir = d;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (!std::filesystem::is_directory(dir))
        {
            throw std::runtime_error("DOLLAMA_A22_DUMP_DIR を作れない: " + d);
        }
        if (std::filesystem::exists(dir / "index.json"))
        {
            throw std::runtime_error("DOLLAMA_A22_DUMP_DIR に既存の index.json がある (上書きしない): " + d);
        }
        enabled  = true;
        estimate = estimate_bytes();
        std::cout << "[A22-DUMP] dir=" << d << " 見積り=" << estimate << " bytes (" << (estimate >> 20) << " MiB)\n";
    }

    void put(const std::string& name, const char* dtype, const std::vector<size_t>& shape, const void* p, size_t nbytes)
    {
        if (!enabled)
        {
            return;
        }
        const std::filesystem::path f = dir / (name + ".bin");
        if (std::filesystem::exists(f))
        {
            errors.push_back("ダンプ先に既存ファイルがある (上書きしない): " + f.string());
            return;
        }
        std::ofstream o(f, std::ios::binary);
        o.write(static_cast<const char*>(p), static_cast<std::streamsize>(nbytes));
        o.close();
        if (!o)
        {
            errors.push_back("ダンプの書き込みに失敗: " + f.string());
            return;
        }
        nlohmann::json e;
        e["name"]   = name;
        e["file"]   = name + ".bin";
        e["dtype"]  = dtype;
        e["shape"]  = shape;
        e["bytes"]  = nbytes;
        e["sha256"] = sha256_hex(static_cast<const uint8_t*>(p), nbytes);
        entries.push_back(e);
        bytes += nbytes;
    }

    void finish()
    {
        if (!enabled)
        {
            return;
        }
        if (entries.empty())
        {
            std::cout << "[A22-DUMP] entries 0 のため index.json は書かない (abort か未実行)\n";
            return;
        }
        const std::filesystem::path f = dir / "index.json";
        if (std::filesystem::exists(f))
        {
            errors.push_back("index.json が既にある (上書きしない): " + f.string());
            return;
        }
        nlohmann::json j;
        j["schema"]          = "anima_a22_dump_v1";
        j["byte_order"]      = "little";
        j["estimated_bytes"] = estimate;
        j["written_bytes"]   = bytes;
        j["entries"]         = entries;
        std::ofstream o(f, std::ios::binary);
        o << j.dump(1) << "\n";
        o.close();
        if (!o)
        {
            errors.push_back("index.json の書き込みに失敗: " + f.string());
            return;
        }
        std::cout << "[A22-DUMP] index.json entries=" << entries.size() << " written=" << bytes << " bytes\n";
    }
};

// ----------------------------------------------------------------
// CUDA / cuBLAS の小物 (切り分け用)
// ----------------------------------------------------------------
void par_cuda(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
    {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e) + " (" + what + ")");
    }
}
#define PAR_CUDA(call) par_cuda((call), #call)
#define PAR_CUBLAS(call)                                                                                           \
    do                                                                                                             \
    {                                                                                                              \
        const cublasStatus_t st_ = (call);                                                                         \
        if (st_ != CUBLAS_STATUS_SUCCESS)                                                                          \
        {                                                                                                          \
            throw std::runtime_error(std::string("cuBLAS error ") + std::to_string(static_cast<int>(st_)) + " (" + #call + ")"); \
        }                                                                                                          \
    } while (0)

template <typename T>
struct Dev
{
    T* p = nullptr;
    explicit Dev(size_t n) { PAR_CUDA(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    Dev(const Dev&)            = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev()
    {
        if (p != nullptr)
        {
            cudaFree(p);
        }
    }
};

struct Cublas
{
    cublasHandle_t h = nullptr;
    Cublas() { PAR_CUBLAS(cublasCreate(&h)); }
    Cublas(const Cublas&)            = delete;
    Cublas& operator=(const Cublas&) = delete;
    ~Cublas()
    {
        if (h != nullptr)
        {
            cublasDestroy(h);
        }
    }
};

// gemm.cu の gemm_cublas (launch_gemm_fp16 の cuBLAS 経路・transB=true) と同じ引数で GemmEx を呼ぶ。
// 違いは handle (自前) と C の型だけ。row-major C[M,N] = A[M,K] * B[N,K]^T を col-major C^T[N,M] として計算する。
void gemm_ex_nt(cublasHandle_t h, const __half* A, const __half* B, void* C, cudaDataType ctype, int M, int N, int K)
{
    const float alpha = 1.0f, beta = 0.0f;
    PAR_CUBLAS(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, K, A, CUDA_R_16F, K, &beta, C, ctype, N, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

const __half* weight_f16(const AnimaWeights& w, int block, const std::string& tail, size_t numel)
{
    const std::string     name = "blocks." + std::to_string(block) + "." + tail;
    const AnimaDevTensor* t    = w.find_f16(name);
    if (t == nullptr || t->numel != numel)
    {
        throw std::runtime_error("FP16 重みが無い / 要素数が違う: " + name);
    }
    return static_cast<const __half*>(t->ptr);
}

// ----------------------------------------------------------------
// (block, phase) 単位の共有ゲート (R' / B2' / GOLD / RRR)。結果は 4 組 (chained/iso x f32out/f16out) すべての行へ反映する。
// ----------------------------------------------------------------
struct SharedGate
{
    std::vector<std::pair<Verdict, std::string>> items;  // (判定, 理由)
    std::vector<std::string>                     lines;  // 1 回だけ出す行
    bool                                         rrr_problem = false;

    void add(Verdict v, const std::string& why) { items.emplace_back(v, why); }
};

std::string bname(int b, const std::string& ph)
{
    return "b" + std::to_string(b) + " " + ph;
}

// RRR の変種 1 本: GEMM 出力 (FP16・デバイス) から qk-norm -> split_heads -> RoPE まで回して host へ。
// normed が非 null なら、RoPE を掛ける直前の q/k_normed (FP16・split_heads 後の [H,S,Dh]) もホストへ取る。
void finish_qk(const __half* gemm_out, const __half* wnorm, const float* d_cos, const float* d_sin, __half* work, __half* heads, std::vector<uint16_t>& roped,
               std::vector<uint16_t>* normed = nullptr)
{
    const size_t SC = static_cast<size_t>(kS) * kC;
    PAR_CUDA(cudaMemcpy(work, gemm_out, SC * sizeof(__half), cudaMemcpyDeviceToDevice));
    launch_rms_norm_rows_f16(work, wnorm, work, static_cast<long long>(kS) * kH, kDh, 1e-5f);  // anima_block.cpp の eps_qk と同じ
    launch_split_heads_b(work, heads, 1, kS, kH, kDh);
    if (normed != nullptr)
    {
        PAR_CUDA(cudaDeviceSynchronize());
        normed->resize(static_cast<size_t>(kH) * kS * kDh);
        PAR_CUDA(cudaMemcpy(normed->data(), heads, normed->size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));  // RoPE 直前の q/k_normed
    }
    launch_rope_apply_f16(heads, d_cos, d_sin, 1, kH, kS, kDh, kDh / 2);
    PAR_CUDA(cudaDeviceSynchronize());
    roped.resize(static_cast<size_t>(kH) * kS * kDh);
    PAR_CUDA(cudaMemcpy(roped.data(), heads, roped.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
}

// R' 判定 + 行の組み立て (sims は 1 本か 2 本。2 本なら悪い方を採る)。
struct REval
{
    RPrime                   worst = RPrime::Premise;
    double                   max_r = 0.0;
    std::vector<RStats>      stats;
};

REval eval_r(const std::vector<uint16_t>& cpp, const std::vector<const std::vector<float>*>& sims)
{
    REval e;
    for (const auto* sm : sims)
    {
        RStats st = compute_r_stats(cpp.data(), sm->data(), kH, kS, kDh);
        const RPrime v = judge_rprime(st);
        if (static_cast<int>(v) > static_cast<int>(e.worst))
        {
            e.worst = v;
        }
        e.max_r = std::max(e.max_r, st.max_r);
        e.stats.push_back(std::move(st));
    }
    return e;
}

// 切り分け (D3): attn1 前半を公開 launch 関数で anima_block.cpp の exec_branch と同じ演算順・同じ op/ld で組み直し、射影 GEMM だけ 4 変種で回す。
//   写し元 (src/infer/anima_block.cpp):
//     LN+変調  : launch_ln_modulate_ld(d_x, m, m+C, h, 1, S, C, 3C, 1e-6)           (:267)
//     q/k 射影 : launch_gemm_fp16(h, w, out, S, C, C, 1, 0, transA=false, transB=true)  (:308-309 attn1 は Sk=S・Kin=C)
//     qk-norm  : launch_rms_norm_rows_f16(q, wqn, q, S*H, Dh, 1e-5)                  (:313-314)
//     分割     : launch_split_heads_b(q, qh, 1, S, H, Dh)                             (:316-317)
//     RoPE     : launch_rope_apply_f16(qh, cos, sin, 1, H, S, Dh, Dh/2)               (:323-324)
//   m は C++ 実行の Taps (mod_m) をそのまま使う (変調の計算は切り分けの対象外・bit 同一の入力)。
//   (a) launch_gemm_fp16 / (b) 自前 handle の DEFAULT_MATH GemmEx / (c) (b) + CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION /
//   (d) 自前 handle FP32 出力 -> ホスト RNE で FP16。gemm.cu の handle は static で math mode を変えられないため自前 handle を使う。
void run_rrr(const AnimaWeights& w, const BlockData& d, const CppRun& cr, int b, const std::string& ph, const std::vector<const std::vector<float>*>* const (&sims)[2],
             Dumper& dump, SharedGate& g)
{
    const size_t SC = static_cast<size_t>(kS) * kC;
    const size_t HN = static_cast<size_t>(kH) * kS * kDh;
    const std::string tag = "[A22-RRR] " + bname(b, ph);

    const __half* wq  = weight_f16(w, b, "self_attn.q_proj.weight", static_cast<size_t>(kC) * kC);
    const __half* wk  = weight_f16(w, b, "self_attn.k_proj.weight", static_cast<size_t>(kC) * kC);
    const __half* wqn = weight_f16(w, b, "self_attn.q_norm.weight", kDh);
    const __half* wkn = weight_f16(w, b, "self_attn.k_norm.weight", kDh);

    Dev<float>  d_x(SC), d_m(static_cast<size_t>(3) * kC), d_cos(static_cast<size_t>(kS) * kDh), d_sin(static_cast<size_t>(kS) * kDh);
    Dev<__half> d_h(SC), d_work(SC), d_heads(SC);
    std::unique_ptr<Dev<__half>> d_proj[4][2];
    for (int v = 0; v < 4; ++v)
    {
        for (int q = 0; q < 2; ++q)
        {
            d_proj[v][q] = std::make_unique<Dev<__half>>(SC);
        }
    }
    Dev<float>  d_f32(SC);
    PAR_CUDA(cudaMemcpy(d_x.p, d.in.data(), SC * sizeof(float), cudaMemcpyHostToDevice));
    PAR_CUDA(cudaMemcpy(d_m.p, cr.mod_m[0].data(), static_cast<size_t>(3) * kC * sizeof(float), cudaMemcpyHostToDevice));
    PAR_CUDA(cudaMemcpy(d_cos.p, d.rcos.data(), static_cast<size_t>(kS) * kDh * sizeof(float), cudaMemcpyHostToDevice));
    PAR_CUDA(cudaMemcpy(d_sin.p, d.rsin.data(), static_cast<size_t>(kS) * kDh * sizeof(float), cudaMemcpyHostToDevice));
    launch_ln_modulate_ld(d_x.p, d_m.p, d_m.p + kC, d_h.p, 1, kS, kC, 3 * kC, 1e-6f);

    Cublas hd, hr;  // hd = DEFAULT_MATH / hr = DISALLOW_REDUCED_PRECISION_REDUCTION
    PAR_CUBLAS(cublasSetMathMode(hd.h, CUBLAS_DEFAULT_MATH));
    PAR_CUBLAS(cublasSetMathMode(hr.h, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));

    static const char* const vname[4] = {"a_lib", "b_default", "c_noreduced", "d_f32out_rne"};
    const __half*            wmat[2]  = {wq, wk};
    const __half*            wnrm[2]  = {wqn, wkn};
    const char*              qk[2]    = {"q", "k"};
    const std::vector<uint16_t>* cpp_roped[2] = {&cr.q_roped, &cr.k_roped};

    std::vector<uint16_t> proj[4][2];   // GEMM 直後の FP16 (ホスト)
    std::vector<uint16_t> roped[4][2];  // 最後まで回した RoPE 後
    std::vector<uint16_t> normed_a[2];  // (a) の RoPE 直前 q/k_normed (事前登録 2 の (1) 用)
    for (int q = 0; q < 2; ++q)
    {
        launch_gemm_fp16(d_h.p, wmat[q], d_proj[0][q]->p, kS, kC, kC, 1.0f, 0.0f, false, true);   // (a)
        gemm_ex_nt(hd.h, d_h.p, wmat[q], d_proj[1][q]->p, CUDA_R_16F, kS, kC, kC);                // (b)
        gemm_ex_nt(hr.h, d_h.p, wmat[q], d_proj[2][q]->p, CUDA_R_16F, kS, kC, kC);                // (c)
        gemm_ex_nt(hd.h, d_h.p, wmat[q], d_f32.p, CUDA_R_32F, kS, kC, kC);                       // (d) FP32 出力
        PAR_CUDA(cudaDeviceSynchronize());
        {
            std::vector<float>    f32(SC);
            std::vector<uint16_t> h16(SC);
            PAR_CUDA(cudaMemcpy(f32.data(), d_f32.p, SC * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < SC; ++i)
            {
                h16[i] = f32_to_f16_rne(f32[i]);
            }
            PAR_CUDA(cudaMemcpy(d_proj[3][q]->p, h16.data(), SC * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
        for (int v = 0; v < 4; ++v)
        {
            proj[v][q].resize(SC);
            PAR_CUDA(cudaMemcpy(proj[v][q].data(), d_proj[v][q]->p, SC * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            finish_qk(d_proj[v][q]->p, wnrm[q], d_cos.p, d_sin.p, d_work.p, d_heads.p, roped[v][q], v == 0 ? &normed_a[q] : nullptr);
        }
    }

    // 前提ゲート: (a) 経由の roped が Taps と bit 一致。
    bool premise = true;
    for (int q = 0; q < 2; ++q)
    {
        if (roped[0][q] != *cpp_roped[q])
        {
            premise = false;
            g.lines.push_back(tag + " " + qk[q] + " 前提不成立: (a) 経由の roped が C++ Taps と bit 一致しない (切り分け無効・メインへ戻す)");
        }
    }
    if (!premise)
    {
        for (int q = 0; q < 2; ++q)
        {
            g.lines.push_back("[A22-ROPE] " + bname(b, ph) + " " + qk[q] + " 未実施 (RRR 前提不成立)");
        }
        g.rrr_problem = true;
        return;
    }
    g.lines.push_back(tag + " premise OK: (a) 経由の q/k_roped は C++ Taps と bit 一致 (math mode は DEFAULT / 自前 handle 2 本)");

    // RoPE 単体の独立検証 (事前登録 2 の (1)): (a) の q/k_normed をホスト double で回転 -> RNE -> kernel 出力 (= Taps と bit 一致) と比較。
    for (int q = 0; q < 2; ++q)
    {
        const RopeCheckStat rs = rope_check_double(normed_a[q].data(), roped[0][q].data(), d.rcos.data(), d.rsin.data(), kH, kS, kDh);
        g.lines.push_back("[A22-ROPE] " + bname(b, ph) + " " + qk[q] + " mismatch=" + std::to_string(rs.mismatch) + "/" + std::to_string(rs.n) + " max_ulp=" +
                          std::to_string(rs.max_ulp) + " n_ge2ulp=" + std::to_string(rs.n_ge2ulp) + " (double 参照との差・info) n_nomatch=" + std::to_string(rs.n_nomatch) + " ROPE=" + (rs.pass() ? "PASS" : "FAIL"));
        if (!rs.pass())
        {
            g.add(Verdict::Fail, std::string("ROPE(") + qk[q] + " max_ulp=" + std::to_string(rs.max_ulp) + " n_nomatch=" + std::to_string(rs.n_nomatch) + ")");
        }
    }

    for (int q = 0; q < 2; ++q)
    {
        // 射影 GEMM 直後の FP16 の (a)〜(d) ペア比較
        for (int x = 0; x < 4; ++x)
        {
            for (int y = x + 1; y < 4; ++y)
            {
                size_t mism = 0;
                int    mx   = 0;
                for (size_t i = 0; i < SC; ++i)
                {
                    if (proj[x][q][i] != proj[y][q][i])
                    {
                        ++mism;
                        mx = std::max(mx, half_ulp_distance(proj[x][q][i], proj[y][q][i]));
                    }
                }
                g.lines.push_back(tag + " " + qk[q] + " gemm " + vname[x] + " vs " + vname[y] + " mismatch=" + std::to_string(mism) + "/" + std::to_string(SC) +
                                  " max_ulp=" + std::to_string(mx));
            }
        }
        // 最後まで回した roped の R'
        for (int v = 0; v < 4; ++v)
        {
            const REval e = eval_r(roped[v][q], *sims[q]);
            size_t      mism = 0;
            for (size_t i = 0; i < HN; ++i)
            {
                if (roped[v][q][i] != (*cpp_roped[q])[i])
                {
                    ++mism;
                }
            }
            g.lines.push_back(tag + " " + qk[q] + " roped " + vname[v] + " R'=" + rprime_name(e.worst) + " max_r=" + fnum(e.max_r) + " vs_cpp_mismatch=" +
                              std::to_string(mism));
        }
    }
    // 生ダンプ: C++ と各変種の q/k_roped
    for (int q = 0; q < 2; ++q)
    {
        const std::string base = "b" + std::to_string(b) + "_" + ph + "_attn1_" + qk[q] + "_roped_";
        dump.put(base + "cpp", "float16", {static_cast<size_t>(kH), static_cast<size_t>(kS), static_cast<size_t>(kDh)}, cpp_roped[q]->data(), HN * 2);
        for (int v = 0; v < 4; ++v)
        {
            dump.put(base + vname[v], "float16", {static_cast<size_t>(kH), static_cast<size_t>(kS), static_cast<size_t>(kDh)}, roped[v][q].data(), HN * 2);
        }
        // RoPE 直前の q/k_normed (a)。命名は roped と同形式
        dump.put("b" + std::to_string(b) + "_" + ph + "_attn1_" + qk[q] + "_normed_a_lib", "float16", {static_cast<size_t>(kH), static_cast<size_t>(kS), static_cast<size_t>(kDh)},
                 normed_a[q].data(), HN * 2);
    }
}

// golden の q/k_normed を FP32 で RoPE 回転した参照 ([H,S,Dh]・double 累積)。y_d = a*c_d - b*s_d / y_{d+64} = b*c_{d+64} + a*s_{d+64} (rope_apply.cu:41-42)。
std::vector<double> rope_reference(const std::vector<float>& normed, const std::vector<float>& cs, const std::vector<float>& sn)
{
    std::vector<double> out(normed.size());
    for (int h = 0; h < kH; ++h)
    {
        for (int s = 0; s < kS; ++s)
        {
            const size_t base = (static_cast<size_t>(h) * kS + s) * kDh;
            const size_t tb   = static_cast<size_t>(s) * kDh;
            for (int dd = 0; dd < kDh / 2; ++dd)
            {
                const double a = normed[base + dd], bb = normed[base + dd + kDh / 2];
                out[base + dd]            = a * cs[tb + dd] - bb * sn[tb + dd];
                out[base + dd + kDh / 2]  = bb * cs[tb + dd + kDh / 2] + a * sn[tb + dd + kDh / 2];
            }
        }
    }
    return out;
}

SharedGate shared_gates(const AnimaWeights& w, const Phase& ph, int b, const BlockData& d, const CppRun (&runs)[2][2], Dumper& dump)
{
    SharedGate    g;
    const std::string nm = bname(b, ph.name);
    const size_t  SC = static_cast<size_t>(kS) * kC;
    const size_t  HN = static_cast<size_t>(kH) * kS * kDh;

    // ---- GOLD: RoPE 表の関係 (R' の pair_norm 共有の前提) ----
    {
        const RopeTableRelations rel = check_rope_table_relations(d.rcos.data(), d.rsin.data(), kS, kDh);
        const size_t tn = count_rope_t_axis_nonidentity(d.rcos.data(), d.rsin.data(), kS, kDh);
        g.lines.push_back("[A22-GOLD] " + nm + " rope_table cos[d]==cos[d+64] bad=" + std::to_string(rel.cos_bad) + " sin[d]==sin[d+64] bad=" +
                          std::to_string(rel.sin_bad) + " t_axis_nonidentity=" + std::to_string(tn) + " (info・T=1 なら 0)");
        if (rel.cos_bad != 0 || rel.sin_bad != 0)
        {
            g.add(Verdict::Fail, "GOLD.rope_table(cos_bad=" + std::to_string(rel.cos_bad) + " sin_bad=" + std::to_string(rel.sin_bad) + ")");
        }
    }

    // ---- R' の前提: 4 組の C++ q/k_roped が bit 一致 ----
    bool same = true;
    for (int s = 0; s < 2; ++s)
    {
        for (int c = 0; c < 2; ++c)
        {
            if (runs[s][c].q_roped != runs[0][0].q_roped || runs[s][c].k_roped != runs[0][0].k_roped)
            {
                same = false;
            }
        }
    }
    g.lines.push_back("[A22-R] " + nm + " C++ q/k_roped は chained/iso x f32out/f16out の 4 組で bit " + (same ? "一致" : "不一致 (FAIL)"));
    if (!same)
    {
        g.add(Verdict::Fail, "R'.premise(C++ q/k_roped が 4 組で bit 一致しない)");
    }

    // ---- R' ----
    std::vector<const std::vector<float>*> sq{&d.sim[0].q_roped}, sk{&d.sim[0].k_roped};
    if (d.sim[1].q_roped != d.sim[0].q_roped)
    {
        sq.push_back(&d.sim[1].q_roped);
        g.lines.push_back("[A22-R] " + nm + " 注意: sim f32out と f16out の q_roped が異なる (両方で判定し悪い方を採る)");
    }
    if (d.sim[1].k_roped != d.sim[0].k_roped)
    {
        sk.push_back(&d.sim[1].k_roped);
        g.lines.push_back("[A22-R] " + nm + " 注意: sim f32out と f16out の k_roped が異なる (両方で判定し悪い方を採る)");
    }
    const std::vector<uint16_t>* cq[2] = {&runs[0][0].q_roped, &runs[0][0].k_roped};
    const std::vector<const std::vector<float>*>* const ss[2] = {&sq, &sk};
    const char* qkn[2] = {"q", "k"};
    for (int q = 0; q < 2; ++q)
    {
        const REval e = eval_r(*cq[q], *ss[q]);
        for (size_t i = 0; i < e.stats.size(); ++i)
        {
            const RStats& st = e.stats[i];
            g.lines.push_back("[A22-R] " + nm + " " + qkn[q] + " R'=" + rprime_name(judge_rprime(st)) + " max_r=" + fnum(st.max_r) + " n_gt1=" + std::to_string(st.n_gt1) +
                              "/" + std::to_string(st.n) + " (" + fnum(st.frac_gt1()) + ") n_gt4=" + std::to_string(st.n_gt4) + (e.stats.size() > 1 ? " sim=" + std::string(kSchemes[i]) : ""));
            g.lines.push_back("[A22-R] " + nm + " " + qkn[q] + " bias " + (st.n_gt1 ? format_r_bias(st) : std::string("r>1 無し")));
        }
        if (e.worst != RPrime::Premise)
        {
            g.add(rprime_verdict(e.worst), std::string("R'.") + qkn[q] + "(" + rprime_name(e.worst) + " max_r=" + fnum(e.max_r) + ")");
        }
    }

    // ---- GOLD: 対 golden 物差し (値のみ) ----
    if (d.gold_qn.empty() || d.gold_kn.empty())
    {
        g.lines.push_back("[A22-GOLD] " + nm + " golden q/k_normed を使えない: " + d.gold_err + " (停止してメインへ)");
        g.add(Verdict::Fail, "GOLD.normed_unavailable");
    }
    else
    {
        for (int q = 0; q < 2; ++q)
        {
            const std::vector<double> ref = rope_reference(q == 0 ? d.gold_qn : d.gold_kn, d.rcos, d.rsin);
            std::vector<float>        cf(HN);
            for (size_t i = 0; i < HN; ++i)
            {
                cf[i] = f16_to_f32((*cq[q])[i]);
            }
            std::string line = "[A22-GOLD] " + nm + " " + qkn[q] + "_roped vs golden_normed*RoPE(FP32) rel_l2 cpp=" + fnum(measure_flat<float, double>(cf.data(), ref.data(), HN).rel_l2);
            for (size_t i = 0; i < ss[q]->size(); ++i)
            {
                line += " sim_" + std::string(kSchemes[i]) + "=" + fnum(measure_flat<float, double>((*ss[q])[i]->data(), ref.data(), HN).rel_l2);
            }
            g.lines.push_back(line + " (値のみ・判定なし)");
        }
    }

    // ---- B2' (iso 入力・同 block/phase/枝で round16(y_f32out) vs y_f16out) ----
    for (int i = 0; i < 3; ++i)
    {
        size_t         unrep = 0;
        const UlpStat  st    = b2prime_stat(runs[0][1].y[i].data(), runs[1][1].y[i].data(), SC, unrep);
        const bool     ok    = judge_b2prime(st, unrep);
        g.lines.push_back("[A22-B2] " + nm + " iso " + kBranchNames[i] + " round16(y_f32out) vs y_f16out mismatch=" + std::to_string(st.mismatch) + "/" + std::to_string(st.n) + " (" +
                          fnum(st.frac()) + ") max_ulp=" + std::to_string(st.max_ulp) + " f16out_unrepresentable=" + std::to_string(unrep) + " B2'=" + (ok ? "PASS" : "FAIL"));
        if (!ok)
        {
            g.add(Verdict::Fail, std::string("B2'(") + kBranchNames[i] + " max_ulp=" + std::to_string(st.max_ulp) + " unrep=" + std::to_string(unrep) + ")");
        }
    }

    // ---- RRR (表示のみ) ----
    try
    {
        run_rrr(w, d, runs[0][0], b, ph.name, ss, dump, g);
    }
    catch (const std::exception& e)
    {
        g.lines.push_back("[A22-RRR] " + nm + " ERROR: " + e.what() + " (切り分け不成立・メインへ戻す)");
        g.rrr_problem = true;
    }

    // ---- 生ダンプ: y (枝ごと・32 組) ----
    for (int s = 0; s < 2; ++s)
    {
        for (int c = 0; c < 2; ++c)
        {
            for (int i = 0; i < 3; ++i)
            {
                dump.put("b" + std::to_string(b) + "_" + ph.name + "_" + (c == 0 ? "chained" : "iso") + "_" + kSchemes[s] + "_" + kBranchNames[i] + "_y", "float32",
                         {static_cast<size_t>(kS), static_cast<size_t>(kC)}, runs[s][c].y[i].data(), SC * sizeof(float));
            }
        }
    }
    return g;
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
        for (const auto& sl : r.sub_lines)
        {
            std::cout << sl << std::endl;
        }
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
    Dumper dumper;
    bool   rrr_problem = false;
    auto finish = [&]() -> int
    {
        dumper.finish();
        for (const auto& e : dumper.errors)
        {
            std::cout << "[A22] FAIL: " << e << "\n";
            ++n_fail;
        }
        if (n_total != 32)
        {
            std::cout << "[A22] FAIL: 結果行が 32 組でない (" << n_total << ")\n";
            ++n_fail;
        }
        std::cout << "[A22] SUMMARY combos=" << n_total << " pass=" << n_pass << " hold=" << n_hold << " fail=" << n_fail << " rrr_problem=" << (rrr_problem ? 1 : 0) << "\n";
        if (n_fail > 0)
        {
            return 1;
        }
        return (n_hold > 0 || rrr_problem) ? 2 : 0;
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

    if (const char* dd = std::getenv("DOLLAMA_A22_DUMP_DIR"))
    {
        if (*dd)
        {
            try
            {
                dumper.init(dd);
            }
            catch (const std::exception& e)
            {
                return abort_all(std::string("ダンプ先の初期化に失敗: ") + e.what());
            }
        }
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
                const SharedGate         sg = shared_gates(*weights, ph, b, d, runs, dumper);
                std::vector<ComboResult> rows;
                for (int s = 0; s < 2; ++s)
                {
                    rows.push_back(judge_combo(ph, b, d, rb, s, true, runs));
                    rows.push_back(judge_combo(ph, b, d, rb, s, false, runs));
                }
                for (auto& r : rows)
                {
                    for (const auto& it : sg.items)
                    {
                        r.add(it.first, it.second);  // R' / B2' / GOLD は (block,phase) 単位。4 組すべてに反映
                    }
                }
                for (const auto& l : sg.lines)
                {
                    std::cout << l << std::endl;
                }
                rrr_problem = rrr_problem || sg.rrr_problem;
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
