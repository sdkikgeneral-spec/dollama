#pragma once
// Anima A2-2 / H1 parity ハーネスの共通部 (CUDA 非依存・ヘッダオンリー・C++17 以上)。
//
// 内容:
//   - 指標: rel_l2 / cos / max_abs (gate 掛け・行選択 = massive 分離・delta 差分に対応)・FP16 ulp 比較
//   - 判定の純関数: ゲート A / B1 / B2 の比較式 (閾値は計画 linear-wibbling-giraffe.md H1 節で固定・ここで変えない)
//   - 読み込み: slim manifest / ruler.json / N_floor json (スキーマ依存は load_nfloor 内の 1 か所に閉じる)
//   - 結果行の整形: [A22] b{N} {cond|uncond} {chained|iso} {f32out|f16out} PASS|HOLD|FAIL ...
//
// 閾値は計画の承認で固定済み。A2-2 で観測した値を閾値の緩和にも A3 の閾値にも使わない。
// nlohmann/json が必要 (meson の json_dep)。

#include "io/safetensors.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dollama
{
namespace anima_parity
{

// ----------------------------------------------------------------
// 固定した閾値 (計画 H1 節)
// ----------------------------------------------------------------
constexpr double kGateMTol        = 1e-6;   // ゲート M: m / gate の rel_l2 上限
constexpr double kB1SimFraction   = 0.25;   // ゲート B1: 0.25 x rel(同方式の模擬, golden)
constexpr double kB1FloorMult     = 4.0;    // ゲート B1: 4 x N_floor
constexpr double kB1HoldFraction  = 0.5;    // B1 だけ FAIL のとき、物差しの 0.5 倍以内なら HOLD
constexpr double kB2FloorMult     = 4.0;    // ゲート B2: rel(模擬 f16out, 模擬 f32out) > 4 x N_floor の枝だけ
constexpr double kB2Ratio         = 0.5;    // ゲート B2: rel(C++, 同方式) < 0.5 x rel(C++, 他方式)
constexpr double kRMismatchFrac   = 0.02;   // ゲート R: 不一致要素 <= 2%
constexpr int    kRMaxUlp         = 2;      // ゲート R: 最大 2 ulp

// ----------------------------------------------------------------
// 判定
// ----------------------------------------------------------------
enum class Verdict
{
    Pass = 0,
    Hold = 1,
    Fail = 2,
};

inline const char* verdict_name(Verdict v)
{
    switch (v)
    {
    case Verdict::Pass:
        return "PASS";
    case Verdict::Hold:
        return "HOLD";
    case Verdict::Fail:
        return "FAIL";
    }
    return "FAIL";
}

inline Verdict worse(Verdict a, Verdict b)
{
    return static_cast<int>(a) >= static_cast<int>(b) ? a : b;
}

// ゲート A: 有限で、かつ物差し以下。NaN は不合格。
inline bool judge_a(double rel_cpp_golden, double ruler)
{
    return std::isfinite(rel_cpp_golden) && std::isfinite(ruler) && rel_cpp_golden <= ruler;
}

// ゲート B1 の上限: max(0.25 x rel(同方式の模擬, golden), 4 x N_floor)。
inline double b1_limit(double rel_sim_golden, double nfloor)
{
    return std::max(kB1SimFraction * rel_sim_golden, kB1FloorMult * nfloor);
}

// ゲート B1: rel(C++, 同方式の模擬) <= limit なら PASS。超過したときは、C++ の対 golden 誤差が物差しの 0.5 倍以内なら HOLD・超えれば FAIL。
// rel_cpp_sim / limit が非有限なら FAIL (HOLD にしない)。ruler は物差し (gy は gy_fp32_gate・delta は ruler の delta)。
inline Verdict judge_b1(double rel_cpp_sim, double limit, double rel_cpp_golden, double ruler)
{
    if (!std::isfinite(rel_cpp_sim) || !std::isfinite(limit))
    {
        return Verdict::Fail;  // 非有限は HOLD 帯に入れない
    }
    if (rel_cpp_sim <= limit)
    {
        return Verdict::Pass;
    }
    if (std::isfinite(rel_cpp_golden) && std::isfinite(ruler) && rel_cpp_golden <= kB1HoldFraction * ruler)
    {
        return Verdict::Hold;
    }
    return Verdict::Fail;
}

// ゲート B2 の対象判定: rel(模擬 f16out, 模擬 f32out) > 4 x N_floor の枝だけ。
inline bool b2_applicable(double rel_sim_f16_vs_f32, double nfloor)
{
    return std::isfinite(rel_sim_f16_vs_f32) && rel_sim_f16_vs_f32 > kB2FloorMult * nfloor;
}

// ゲート B2: rel(C++, 同方式) < 0.5 x rel(C++, 他方式)。
inline bool judge_b2(double rel_cpp_same, double rel_cpp_other)
{
    return std::isfinite(rel_cpp_same) && std::isfinite(rel_cpp_other) && rel_cpp_same < kB2Ratio * rel_cpp_other;
}

// ----------------------------------------------------------------
// 指標
// ----------------------------------------------------------------

// 行選択 (massive 分離用)。mask[s] != 0 の行だけを集計する。
struct RowSel
{
    bool              all = true;
    std::vector<char> mask;
    int64_t           count = 0;  // 選ばれた行数 (all のときは S)

    static RowSel all_rows(int64_t S)
    {
        RowSel r;
        r.all   = true;
        r.count = S;
        return r;
    }
    static RowSel only(const std::vector<int64_t>& idx, int64_t S)
    {
        RowSel r;
        r.all = false;
        r.mask.assign(static_cast<size_t>(S), 0);
        for (int64_t i : idx)
        {
            if (i < 0 || i >= S)
            {
                throw std::invalid_argument("RowSel::only: 添字が範囲外");
            }
            r.mask[static_cast<size_t>(i)] = 1;
        }
        r.count = static_cast<int64_t>(std::count(r.mask.begin(), r.mask.end(), static_cast<char>(1)));
        return r;
    }
    static RowSel except(const std::vector<int64_t>& idx, int64_t S)
    {
        RowSel r = only(idx, S);
        for (auto& c : r.mask)
        {
            c = c ? 0 : 1;
        }
        r.count = S - r.count;
        return r;
    }
    bool has(int64_t s) const { return all || mask[static_cast<size_t>(s)] != 0; }
};

struct Metric
{
    double  rel_l2  = std::numeric_limits<double>::quiet_NaN();
    double  cos     = std::numeric_limits<double>::quiet_NaN();
    double  max_abs = std::numeric_limits<double>::quiet_NaN();
    int64_t rows    = 0;
    bool    finite  = true;  // a / ref のどちらかに非有限があれば false
};

// a と ref の指標 (float64 で集計)。gate が非 null なら両者へ列ごとの gate [C] を掛けてから比べる (gate (x) a vs gate (x) ref)。
// a / ref は [S, C] 行優先。ref が 0 のとき rel_l2 は a も 0 なら 0・でなければ inf。
template <typename A, typename B>
inline Metric measure(const float* gate, const A* a, const B* ref, int64_t S, int64_t C, const RowSel& sel)
{
    Metric m;
    double num = 0, den = 0, dot = 0, na = 0, nb = 0, mx = 0;
    bool   fin = true;
    for (int64_t s = 0; s < S; ++s)
    {
        if (!sel.has(s))
        {
            continue;
        }
        ++m.rows;
        for (int64_t c = 0; c < C; ++c)
        {
            const size_t i  = static_cast<size_t>(s * C + c);
            const double g  = gate ? static_cast<double>(gate[c]) : 1.0;
            const double x  = g * static_cast<double>(a[i]);
            const double r  = g * static_cast<double>(ref[i]);
            if (!std::isfinite(x) || !std::isfinite(r))
            {
                fin = false;
                continue;
            }
            const double d = x - r;
            num += d * d;
            den += r * r;
            dot += x * r;
            na += x * x;
            nb += r * r;
            mx = std::max(mx, std::fabs(d));
        }
    }
    m.finite  = fin;
    m.max_abs = mx;
    if (!fin)
    {
        m.rel_l2 = std::numeric_limits<double>::infinity();
        m.cos    = 0.0;
        return m;
    }
    m.rel_l2 = (den == 0.0) ? (num == 0.0 ? 0.0 : std::numeric_limits<double>::infinity()) : std::sqrt(num) / std::sqrt(den);
    m.cos    = (na == 0.0 || nb == 0.0) ? ((na == nb) ? 1.0 : 0.0) : dot / (std::sqrt(na) * std::sqrt(nb));
    return m;
}

// 平坦配列版 (n 要素・gate なし・全行)。
template <typename A, typename B>
inline Metric measure_flat(const A* a, const B* ref, size_t n)
{
    return measure<A, B>(nullptr, a, ref, 1, static_cast<int64_t>(n), RowSel::all_rows(1));
}

// delta 指標: rel_l2((a_out - in), (ref_out - in))。差は float64 で取る (out と in の差は out より桁違いに小さいことがあるため)。
inline Metric measure_delta(const float* in, const float* a_out, const float* ref_out, size_t n)
{
    Metric m;
    double num = 0, den = 0, dot = 0, na = 0, nb = 0, mx = 0;
    bool   fin = true;
    for (size_t i = 0; i < n; ++i)
    {
        const double x = static_cast<double>(a_out[i]) - static_cast<double>(in[i]);
        const double r = static_cast<double>(ref_out[i]) - static_cast<double>(in[i]);
        if (!std::isfinite(x) || !std::isfinite(r))
        {
            fin = false;
            continue;
        }
        const double d = x - r;
        num += d * d;
        den += r * r;
        dot += x * r;
        na += x * x;
        nb += r * r;
        mx = std::max(mx, std::fabs(d));
    }
    m.rows    = 1;
    m.finite  = fin;
    m.max_abs = mx;
    if (!fin)
    {
        m.rel_l2 = std::numeric_limits<double>::infinity();
        m.cos    = 0.0;
        return m;
    }
    m.rel_l2 = (den == 0.0) ? (num == 0.0 ? 0.0 : std::numeric_limits<double>::infinity()) : std::sqrt(num) / std::sqrt(den);
    m.cos    = (na == 0.0 || nb == 0.0) ? ((na == nb) ? 1.0 : 0.0) : dot / (std::sqrt(na) * std::sqrt(nb));
    return m;
}

// 非有限要素数。
inline size_t count_nonfinite(const float* a, size_t n)
{
    size_t k = 0;
    for (size_t i = 0; i < n; ++i)
    {
        if (!std::isfinite(a[i]))
        {
            ++k;
        }
    }
    return k;
}

// numpy.median 相当 (偶数個は中央 2 値の平均)。
inline double median_of(std::vector<double> v)
{
    if (v.empty())
    {
        return 0.0;
    }
    const size_t n = v.size();
    std::nth_element(v.begin(), v.begin() + n / 2, v.end());
    const double hi = v[n / 2];
    if (n % 2 == 1)
    {
        return hi;
    }
    const double lo = *std::max_element(v.begin(), v.begin() + n / 2);
    return 0.5 * (lo + hi);
}

// massive token (行 max|x| > factor x median(行 max|x|)) の添字。scripts/dollma_anima_a2_ruler.py の massive_mask と同じ定義。
inline std::vector<int64_t> massive_rows(const float* x, int64_t S, int64_t C, double factor)
{
    std::vector<double> row_max(static_cast<size_t>(S), 0.0);
    for (int64_t s = 0; s < S; ++s)
    {
        double mx = 0.0;
        for (int64_t c = 0; c < C; ++c)
        {
            mx = std::max(mx, std::fabs(static_cast<double>(x[static_cast<size_t>(s * C + c)])));
        }
        row_max[static_cast<size_t>(s)] = mx;
    }
    const double         med = median_of(row_max);
    std::vector<int64_t> idx;
    for (int64_t s = 0; s < S; ++s)
    {
        if (row_max[static_cast<size_t>(s)] > factor * med)
        {
            idx.push_back(s);
        }
    }
    return idx;
}

// ---- FP16 ulp 比較 (ゲート R) ----

// FP16 ビット列を単調な整数へ写す (+0 と -0 は 0)。
inline int half_ordered(uint16_t h)
{
    const int mag = h & 0x7fff;
    return (h & 0x8000) ? -mag : mag;
}

// 2 つの FP16 ビット列の ulp 距離。非有限 (exp 全 1) は、ビット一致なら 0・違えば INT_MAX。
inline int half_ulp_distance(uint16_t a, uint16_t b)
{
    const bool na = (a & 0x7c00) == 0x7c00;
    const bool nb = (b & 0x7c00) == 0x7c00;
    if (na || nb)
    {
        return a == b ? 0 : std::numeric_limits<int>::max();
    }
    return std::abs(half_ordered(a) - half_ordered(b));
}

struct UlpStat
{
    size_t n        = 0;
    size_t mismatch = 0;  // ビットが違う要素数
    int    max_ulp  = 0;
    double frac() const { return n ? static_cast<double>(mismatch) / static_cast<double>(n) : 0.0; }
};

// a (FP16 ビット列) と ref (FP32 container・FP16 で表せる値) を比べる。ref は RNE で FP16 へ落として比較する。
// ref -> FP16 の変換関数は呼び出し側が渡す (io/bf16.hpp の f32_to_f16_rne)。
template <typename ToHalf>
inline UlpStat compare_half(const uint16_t* a, const float* ref, size_t n, ToHalf to_half)
{
    UlpStat st;
    st.n = n;
    for (size_t i = 0; i < n; ++i)
    {
        const uint16_t r = to_half(ref[i]);
        if (a[i] != r)
        {
            ++st.mismatch;
            st.max_ulp = std::max(st.max_ulp, half_ulp_distance(a[i], r));
        }
    }
    return st;
}

inline bool judge_r(const UlpStat& st)
{
    return st.n > 0 && st.frac() <= kRMismatchFrac && st.max_ulp <= kRMaxUlp;
}

// ----------------------------------------------------------------
// JSON 読み込み (UTF-8)
// ----------------------------------------------------------------
inline nlohmann::json read_json_file(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
    {
        throw std::runtime_error("読めない: " + path);
    }
    try
    {
        return nlohmann::json::parse(f);
    }
    catch (const std::exception& e)
    {
        throw std::runtime_error("JSON 解析に失敗: " + path + " (" + e.what() + ")");
    }
}

inline const char* const kBranchNames[3] = {"attn1", "attn2", "ff"};

// ---- ruler.json (P1 の物差し) ----
struct RulerBlock
{
    int                  block      = -1;
    int64_t              n_massive  = 0;
    std::vector<int64_t> massive_idx;               // 全件 (len == n_massive を検査済み)
    double               gy_all[3]     = {std::nan(""), std::nan(""), std::nan("")};  // 群 all の gy_fp32_gate rel_l2
    double               gy_massive[3] = {std::nan(""), std::nan(""), std::nan("")};  // 群 massive (n_massive > 0 の block のみ有効)
    double               delta_all     = std::nan("");                                // tfbf16 の delta (群 all) rel_l2 (無ければ NaN)
};

struct Ruler
{
    double                                  massive_factor = 32.0;
    std::map<int, RulerBlock>               blocks;
    std::map<std::string, std::string>      manifest_sha;  // golden キー -> sha256
};

// ruler.json を読む。massive 添字は全件読み len(idx) == n_massive を検査する (旧 ruler の [:64] 切り詰めはここで弾く)。
inline Ruler load_ruler(const std::string& path)
{
    const nlohmann::json j = read_json_file(path);
    Ruler                r;
    if (j.contains("constants") && j["constants"].contains("MASSIVE_FACTOR"))
    {
        r.massive_factor = j["constants"]["MASSIVE_FACTOR"].get<double>();
    }
    if (!j.contains("blocks") || !j["blocks"].is_array() || j["blocks"].empty())
    {
        throw std::runtime_error("ruler: blocks が無い: " + path);
    }
    for (const auto& b : j["blocks"])
    {
        RulerBlock rb;
        rb.block = b.at("block").get<int>();
        if (!b.contains("massive") || !b["massive"].contains("n_massive") || !b["massive"].contains("massive_token_idx"))
        {
            throw std::runtime_error("ruler: b" + std::to_string(rb.block) + " に massive 情報が無い");
        }
        rb.n_massive = b["massive"]["n_massive"].get<int64_t>();
        for (const auto& v : b["massive"]["massive_token_idx"])
        {
            rb.massive_idx.push_back(v.get<int64_t>());
        }
        if (static_cast<int64_t>(rb.massive_idx.size()) != rb.n_massive)
        {
            throw std::runtime_error("ruler: b" + std::to_string(rb.block) + " の massive_token_idx が " + std::to_string(rb.massive_idx.size()) +
                                     " 件で n_massive=" + std::to_string(rb.n_massive) + " と違う (添字の全件保存が必要)");
        }
        if (!b.contains("tfbf16") || !b["tfbf16"].contains("branches"))
        {
            throw std::runtime_error("ruler: b" + std::to_string(rb.block) + " に tfbf16.branches が無い");
        }
        const auto& br = b["tfbf16"]["branches"];
        for (int i = 0; i < 3; ++i)
        {
            const char* n = kBranchNames[i];
            if (!br.contains("all") || !br["all"].contains(n) || !br["all"][n].contains("gy_fp32_gate"))
            {
                throw std::runtime_error(std::string("ruler: b") + std::to_string(rb.block) + "/" + n + " に群 all の gy_fp32_gate が無い");
            }
            rb.gy_all[i] = br["all"][n]["gy_fp32_gate"].at("rel_l2").get<double>();
            if (rb.n_massive > 0)
            {
                if (!br.contains("massive") || !br["massive"].contains(n) || !br["massive"][n].contains("gy_fp32_gate") ||
                    !br["massive"][n]["gy_fp32_gate"].contains("rel_l2"))
                {
                    throw std::runtime_error(std::string("ruler: massive block b") + std::to_string(rb.block) + "/" + n + " に群 massive の物差しが無い");
                }
                rb.gy_massive[i] = br["massive"][n]["gy_fp32_gate"]["rel_l2"].get<double>();
            }
        }
        const auto& tf = b["tfbf16"];
        if (tf.contains("delta") && tf["delta"].contains("all") && tf["delta"]["all"].contains("rel_l2"))
        {
            rb.delta_all = tf["delta"]["all"]["rel_l2"].get<double>();
        }
        r.blocks[rb.block] = rb;
    }
    if (j.contains("manifest") && j["manifest"].is_object())
    {
        for (auto it = j["manifest"].begin(); it != j["manifest"].end(); ++it)
        {
            if (it.value().contains("sha256"))
            {
                r.manifest_sha[it.key()] = it.value()["sha256"].get<std::string>();
            }
        }
    }
    return r;
}

// ---- slim manifest (P5 の出力) ----
struct SlimManifest
{
    std::string                                              dir;
    std::string                                              status;
    std::string                                              capture_phase;  // 無ければ空 (cond の旧 manifest)
    std::vector<int>                                         blocks;
    std::map<int, std::map<std::string, std::string>>        tensor_sha;     // block -> テンソル名 -> sha256
    std::map<int, std::string>                               file;           // block -> ファイル名
};

inline std::string path_join(const std::string& dir, const std::string& name)
{
    if (dir.empty())
    {
        return name;
    }
    const char last = dir.back();
    return (last == '/' || last == '\\') ? dir + name : dir + "/" + name;
}

// slim ディレクトリの manifest.json を読む。status は VALID だけ受理し、INVALID.* は拒否する。
// expect_phase = "cond" / "uncond"。manifest に capture_phase があれば一致必須・無ければ cond のときだけ受理する (旧 manifest)。
// smoke / partial の manifest は受理しない。
inline SlimManifest load_slim_manifest(const std::string& dir, const std::string& expect_phase)
{
    const std::string path = path_join(dir, "manifest.json");
    const auto        j    = read_json_file(path);
    SlimManifest      m;
    m.dir    = dir;
    m.status = j.value("status", std::string());
    if (m.status.rfind("INVALID", 0) == 0)
    {
        throw std::runtime_error("slim manifest が " + m.status + ": " + path);
    }
    if (m.status != "VALID")
    {
        throw std::runtime_error("slim manifest の status が VALID でない ('" + m.status + "'): " + path);
    }
    if (j.value("smoke", false) || j.value("partial", false))
    {
        throw std::runtime_error("slim manifest が smoke / partial 由来: " + path);
    }
    m.capture_phase = j.value("capture_phase", std::string());
    if (m.capture_phase.empty())
    {
        if (expect_phase != "cond")
        {
            throw std::runtime_error("slim manifest に capture_phase が無い (" + expect_phase + " には必須): " + path);
        }
    }
    else if (m.capture_phase != expect_phase)
    {
        throw std::runtime_error("slim manifest の capture_phase='" + m.capture_phase + "' が期待 '" + expect_phase + "' と違う: " + path);
    }
    if (!j.contains("files") || !j["files"].is_object())
    {
        throw std::runtime_error("slim manifest に files が無い: " + path);
    }
    for (auto it = j["files"].begin(); it != j["files"].end(); ++it)
    {
        const std::string& key = it.key();  // "block{N}"
        if (key.rfind("block", 0) != 0)
        {
            continue;
        }
        const int b = std::stoi(key.substr(5));
        m.blocks.push_back(b);
        m.file[b] = it.value().at("file").get<std::string>();
        for (auto t = it.value().at("tensors").begin(); t != it.value().at("tensors").end(); ++t)
        {
            m.tensor_sha[b][t.key()] = t.value().at("sha256").get<std::string>();
        }
    }
    std::sort(m.blocks.begin(), m.blocks.end());
    return m;
}

// ruler と slim が同じ golden から作られたことを sha256 で突き合わせる。問題の説明を返す (空 = OK)。
// ruler の manifest キー (golden のテンソル名) のうち slim の各 block に載っているものを比べ、block ごとに 1 件以上の一致を要求する。
inline std::vector<std::string> check_ruler_vs_slim(const Ruler& ruler, const SlimManifest& slim)
{
    std::vector<std::string> errs;
    if (ruler.manifest_sha.empty())
    {
        errs.push_back("ruler に manifest (golden の sha256) が無い");
        return errs;
    }
    for (int b : slim.blocks)
    {
        size_t common = 0;
        for (const auto& kv : slim.tensor_sha.at(b))
        {
            auto it = ruler.manifest_sha.find(kv.first);
            if (it == ruler.manifest_sha.end())
            {
                continue;
            }
            ++common;
            if (it->second != kv.second)
            {
                errs.push_back("sha256 不一致: block" + std::to_string(b) + " " + kv.first);
            }
        }
        if (common == 0)
        {
            errs.push_back("ruler と slim block" + std::to_string(b) + " に共通の golden キーが無い");
        }
    }
    return errs;
}

// ---- N_floor json (加算順だけを変えた模擬どうしの差・schema "anima_nfloor_v1") ----
//   schema / variant / capture_phase / golden_manifest {golden キー: {sha256,...}} / ruler_json_sha256 / script_sha256 / head
//   input_modes / schemes / blocks
//   nfloor      : {"<block>": {"<attn1|attn2|ff>": {"<scheme>": {"<chained|isolated>": float}}}}  (gate_ref (x) y の rel_l2)
//   nfloor_delta: {"<block>": {"<scheme>": float}}                                              (chained の block delta のみ)
// scheme キーは "scheme_f16out" / "scheme_f32out" (内部では "f16out" / "f32out" に正規化)。block キーは文字列。
struct NFloor
{
    std::string                    capture_phase;
    std::map<std::string, std::string> golden_sha;  // golden キー -> sha256
    std::map<std::string, double>  v;               // key = nfloor_key(...)
    std::set<int>                  blocks;          // nfloor / nfloor_delta に現れた block 集合
};

inline std::string nfloor_key(int block, const std::string& scheme /* f16out|f32out */, const std::string& input /* chained|isolated */,
                              const std::string& item /* attn1|attn2|ff|delta */)
{
    return "b" + std::to_string(block) + "/" + scheme + "/" + input + "/" + item;
}

inline std::string strip_scheme_prefix(std::string s)
{
    if (s.rfind("scheme_", 0) == 0)
    {
        s = s.substr(7);
    }
    return s;
}

inline NFloor parse_nfloor(const nlohmann::json& j)
{
    NFloor n;
    if (j.value("schema", std::string()) != "anima_nfloor_v1")
    {
        throw std::runtime_error("n_floor: schema が anima_nfloor_v1 でない ('" + j.value("schema", std::string()) + "')");
    }
    n.capture_phase = j.value("capture_phase", std::string());
    if (n.capture_phase.empty())
    {
        throw std::runtime_error("n_floor: capture_phase が無い");
    }
    if (!j.contains("golden_manifest") || !j["golden_manifest"].is_object() || !j.contains("nfloor") || !j["nfloor"].is_object() ||
        !j.contains("nfloor_delta") || !j["nfloor_delta"].is_object())
    {
        throw std::runtime_error("n_floor: golden_manifest / nfloor / nfloor_delta のいずれかが無い");
    }
    for (auto it = j["golden_manifest"].begin(); it != j["golden_manifest"].end(); ++it)
    {
        if (it.value().contains("sha256"))
        {
            n.golden_sha[it.key()] = it.value()["sha256"].get<std::string>();
        }
    }
    for (auto b = j["nfloor"].begin(); b != j["nfloor"].end(); ++b)
    {
        const int blk = std::stoi(b.key());
        n.blocks.insert(blk);
        for (auto br = b.value().begin(); br != b.value().end(); ++br)
        {
            for (auto sc = br.value().begin(); sc != br.value().end(); ++sc)
            {
                for (auto in = sc.value().begin(); in != sc.value().end(); ++in)
                {
                    if (in.value().is_number())
                    {
                        n.v[nfloor_key(blk, strip_scheme_prefix(sc.key()), in.key(), br.key())] = in.value().get<double>();
                    }
                }
            }
        }
    }
    for (auto b = j["nfloor_delta"].begin(); b != j["nfloor_delta"].end(); ++b)
    {
        const int blk = std::stoi(b.key());
        n.blocks.insert(blk);
        for (auto sc = b.value().begin(); sc != b.value().end(); ++sc)
        {
            if (sc.value().is_number())
            {
                n.v[nfloor_key(blk, strip_scheme_prefix(sc.key()), "chained", "delta")] = sc.value().get<double>();
            }
        }
    }
    return n;
}

// 読み込み + 検査: capture_phase が期待と同じ・golden_manifest の共通キー sha256 が ruler と一致。問題は例外 (= FAIL)。
inline NFloor load_nfloor(const std::string& path, const std::string& expect_phase, const Ruler& ruler)
{
    NFloor n = parse_nfloor(read_json_file(path));
    if (n.capture_phase != expect_phase)
    {
        throw std::runtime_error("n_floor の capture_phase='" + n.capture_phase + "' が期待 '" + expect_phase + "' と違う: " + path);
    }
    size_t common = 0;
    for (const auto& kv : n.golden_sha)
    {
        auto it = ruler.manifest_sha.find(kv.first);
        if (it == ruler.manifest_sha.end())
        {
            continue;
        }
        ++common;
        if (it->second != kv.second)
        {
            throw std::runtime_error("n_floor と ruler の golden sha256 が不一致: " + kv.first);
        }
    }
    if (common == 0)
    {
        throw std::runtime_error("n_floor と ruler に共通の golden キーが無い: " + path);
    }
    return n;
}

// 値を引く。無ければ NaN (呼び出し側が FAIL にする。0 として黙って通さない)。
inline double nfloor_get(const NFloor& n, int block, const std::string& scheme, const std::string& input, const std::string& item)
{
    auto it = n.v.find(nfloor_key(block, scheme, input, item));
    return it == n.v.end() ? std::numeric_limits<double>::quiet_NaN() : it->second;
}

// ----------------------------------------------------------------
// テンソル読み込み (SafeTensors の F32 を FP32 vector へ)
// ----------------------------------------------------------------
inline std::vector<float> load_f32(const SafeTensors& st, const std::string& name, size_t expect_numel = 0)
{
    if (!st.contains(name))
    {
        throw std::runtime_error("テンソルが無い: " + name);
    }
    if (st.dtype(name) != StDtype::F32)
    {
        throw std::runtime_error("F32 でない: " + name);
    }
    size_t         nbytes = 0;
    const uint8_t* p      = st.tensor_bytes(name, nbytes);
    const size_t   n      = nbytes / sizeof(float);
    if (expect_numel != 0 && n != expect_numel)
    {
        throw std::runtime_error("要素数が違う: " + name + " (" + std::to_string(n) + " != " + std::to_string(expect_numel) + ")");
    }
    std::vector<float> out(n);
    std::memcpy(out.data(), p, n * sizeof(float));
    return out;
}

// ----------------------------------------------------------------
// 期待 block 集合・slim の同一性検査
// ----------------------------------------------------------------
inline const std::set<int>& expected_blocks()
{
    static const std::set<int> b = {0, 15, 25, 27};
    return b;
}

// SHA-256 (FIPS 180-4)。slim のテンソルを manifest の sha256 と照合するための小さな実装 (単体テストで既知ベクタを検査する)。
inline std::string sha256_hex(const uint8_t* data, size_t len)
{
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    auto block = [&](const uint8_t* p)
    {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
        {
            w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) | (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i)
        {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i)
        {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    size_t i = 0;
    for (; i + 64 <= len; i += 64)
    {
        block(data + i);
    }
    uint8_t tail[128] = {0};
    const size_t rem = len - i;
    if (rem)
    {
        std::memcpy(tail, data + i, rem);
    }
    tail[rem] = 0x80;
    const size_t tl = (rem < 56) ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(len) * 8;
    for (int k = 0; k < 8; ++k)
    {
        tail[tl - 1 - k] = static_cast<uint8_t>(bits >> (8 * k));
    }
    block(tail);
    if (tl == 128)
    {
        block(tail + 64);
    }
    char out[65];
    for (int k = 0; k < 8; ++k)
    {
        std::snprintf(out + 8 * k, 9, "%08x", h[k]);
    }
    return std::string(out, 64);
}

// slim ディレクトリに "INVALID." で始まるファイルがあれば、その名前を返す (manifest が VALID でも slim が壊れた run の可能性)。
inline std::vector<std::string> find_invalid_markers(const std::string& dir)
{
    namespace fs = std::filesystem;
    std::vector<std::string> out;
    std::error_code          ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
    {
        const std::string n = it->path().filename().string();
        if (n.rfind("INVALID.", 0) == 0)
        {
            out.push_back(n);
        }
    }
    if (ec)
    {
        throw std::runtime_error("slim ディレクトリを列挙できない: " + dir);
    }
    return out;
}

// SafeTensors 内のテンソルの生バイトの sha256 が manifest の値と一致することを検査する (不一致・manifest に無いは例外)。
inline void verify_tensor_sha(const SafeTensors& st, const std::string& name, const std::map<std::string, std::string>& expected)
{
    auto it = expected.find(name);
    if (it == expected.end())
    {
        throw std::runtime_error("manifest に sha256 が無い: " + name);
    }
    if (!st.contains(name))
    {
        throw std::runtime_error("テンソルが無い: " + name);
    }
    size_t         n = 0;
    const uint8_t* p = st.tensor_bytes(name, n);
    if (sha256_hex(p, n) != it->second)
    {
        throw std::runtime_error("slim のテンソルが manifest の sha256 と不一致: " + name);
    }
}

// ----------------------------------------------------------------
// 結果行
// ----------------------------------------------------------------
inline std::string fmt_e(double x)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3e", x);
    return buf;
}

// 1 組 (block x phase x input x scheme) の結果。
struct ComboResult
{
    int                      block = 0;
    std::string              phase;   // cond | uncond
    std::string              input;   // chained | iso
    std::string              scheme;  // f32out | f16out
    Verdict                  verdict = Verdict::Pass;
    std::vector<std::string> reasons;  // FAIL / HOLD の理由 (ゲート名付き)
    std::vector<std::string> info;     // 数値 (合否に入れない表示を含む)

    void add(Verdict v, const std::string& why)
    {
        verdict = worse(verdict, v);
        if (v != Verdict::Pass)
        {
            reasons.push_back(std::string(verdict_name(v)) + ":" + why);
        }
    }
};

inline std::string format_result_line(const ComboResult& r)
{
    std::ostringstream o;
    o << "[A22] b" << r.block << ' ' << r.phase << ' ' << r.input << ' ' << r.scheme << ' ' << verdict_name(r.verdict);
    for (const auto& s : r.info)
    {
        o << ' ' << s;
    }
    if (!r.reasons.empty())
    {
        o << " | ";
        for (size_t i = 0; i < r.reasons.size(); ++i)
        {
            o << (i ? "; " : "") << r.reasons[i];
        }
    }
    return o.str();
}

}  // namespace anima_parity
}  // namespace dollama
