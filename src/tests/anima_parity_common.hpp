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

#include "io/bf16.hpp"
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
// RoPE 単体の独立検証 (事前登録 2 の (1)・CUDA 非依存の純関数)
// ----------------------------------------------------------------
// double -> FP16 (RNE)。float を経由しない (二重丸めを避ける)。非有限: NaN -> 0x7e00 / 範囲超過 -> inf。
inline uint16_t double_to_f16_rne(double v)
{
    if (std::isnan(v))
    {
        return 0x7e00;
    }
    const uint16_t sign = std::signbit(v) ? 0x8000 : 0;
    const double   a    = std::fabs(v);
    if (a >= 65520.0)  // 65504 と 65536 の中点 (偶数側 = inf) 以上
    {
        return static_cast<uint16_t>(sign | 0x7c00);
    }
    if (a < std::ldexp(1.0, -14))  // 副正規数 (刻みは 2^-24・nearbyint は既定の最近接偶数丸め)
    {
        const double q = std::nearbyint(std::ldexp(a, 24));  // 1024 になれば最小正規数のビット列と一致する
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(q));
    }
    int    e = std::ilogb(a);                                // -14..15
    double t = std::nearbyint(std::ldexp(a, 10 - e));        // [1024, 2048]
    if (t >= 2048.0)
    {
        t = 1024.0;
        ++e;
    }
    if (e > 15)
    {
        return static_cast<uint16_t>(sign | 0x7c00);
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>((e + 15) << 10) | static_cast<uint16_t>(static_cast<int>(t) - 1024));
}

struct RopeCheckStat
{
    size_t n         = 0;
    size_t mismatch  = 0;  // ビットが違う要素数
    int    max_ulp   = 0;
    size_t n_ge2ulp  = 0;  // 差が 2 ulp 以上の要素数 (double 参照基準・info のみ)
    size_t n_nomatch = 0;  // FP32 模擬 3 通り (非契約 / FMA 2 種) のどれとも bit 一致しない要素数 (合否の基準)
    // 合否は n_nomatch のみ。mismatch / max_ulp / n_ge2ulp は double 参照との差の表示用 (FMA 契約で正しい kernel でも出る)。
    bool   pass() const { return n > 0 && n_nomatch == 0; }
};

// RoPE 前の q/k_normed (FP16 [H,S,Dh]) を double で回転し、RNE で FP16 に丸めて kernel 出力 roped と比べる。
// 規約は rope_apply.cu:33-43 と同じ: y_d = a*c0 - b*s0 / y_{d+Dh/2} = b*c1 + a*s1 (c0=cs[s,d]・c1=cs[s,d+Dh/2]・a=x[d]・b=x[d+Dh/2])。
inline RopeCheckStat rope_check_double(const uint16_t* normed, const uint16_t* roped, const float* cs, const float* sn, int H, int S, int Dh)
{
    RopeCheckStat st;
    const int     half = Dh / 2;
    for (int h = 0; h < H; ++h)
    {
        for (int s = 0; s < S; ++s)
        {
            const size_t base = (static_cast<size_t>(h) * S + s) * Dh;
            const size_t tb   = static_cast<size_t>(s) * Dh;
            for (int d = 0; d < half; ++d)
            {
                const double a  = static_cast<double>(f16_to_f32(normed[base + d]));
                const double b  = static_cast<double>(f16_to_f32(normed[base + d + half]));
                const double y0 = a * static_cast<double>(cs[tb + d]) - b * static_cast<double>(sn[tb + d]);
                const double y1 = b * static_cast<double>(cs[tb + d + half]) + a * static_cast<double>(sn[tb + d + half]);
                const uint16_t r[2] = {double_to_f16_rne(y0), double_to_f16_rne(y1)};
                // FP32 模擬 3 通り。非契約側は volatile で積を丸めさせ、ホストコンパイラの FMA 契約を防ぐ。
                const float fa = f16_to_f32(normed[base + d]), fb = f16_to_f32(normed[base + d + half]);
                const float c0 = cs[tb + d], s0 = sn[tb + d], c1 = cs[tb + d + half], s1 = sn[tb + d + half];
                volatile float pa0 = fa * c0, pb0 = fb * s0, pb1 = fb * c1, pa1 = fa * s1;
                const float    va0 = pa0, vb0 = pb0, vb1 = pb1, va1 = pa1;
                volatile float n0 = va0 - vb0, n1 = vb1 + va1;
                const uint16_t cand[2][3] = {
                    {f32_to_f16_rne(n0), f32_to_f16_rne(std::fmaf(fa, c0, -vb0)), f32_to_f16_rne(std::fmaf(-fb, s0, va0))},
                    {f32_to_f16_rne(n1), f32_to_f16_rne(std::fmaf(fb, c1, va1)), f32_to_f16_rne(std::fmaf(fa, s1, vb1))}};
                for (int k = 0; k < 2; ++k)
                {
                    const uint16_t got = roped[base + d + k * half];
                    ++st.n;
                    if (got != cand[k][0] && got != cand[k][1] && got != cand[k][2])
                    {
                        ++st.n_nomatch;
                    }
                    if (got != r[k])
                    {
                        ++st.mismatch;
                        const int u = half_ulp_distance(got, r[k]);
                        st.max_ulp  = std::max(st.max_ulp, u);
                        if (u >= 2)
                        {
                            ++st.n_ge2ulp;
                        }
                    }
                }
            }
        }
    }
    return st;
}

// ----------------------------------------------------------------
// R' (RoPE 後 q/k・2026-11-06 決裁 D1) と B2' (D2) の純関数
// ----------------------------------------------------------------
// 旧 R (不一致率 <= 2% かつ最大 2 ulp) は判定から外し [info] 表示だけにする (judge_r / compare_half は残す)。
// R' は「C++ の RoPE 後 FP16 と模擬の差を、模擬の回転ペアの大きさで決まる丸め幅で割った比 r」で判定する。
//   pair_norm[s,h,d] = sqrt(y_sim[d]^2 + y_sim[d+64]^2)  (d < 64 と相方 d+64 で共有)
//   r = |y_cpp - y_sim| / (sqrt(2) * ulp16(pair_norm) + ulp16(|y_sim|))
//   PREMISE = max r <= 2 かつ (r > 1 の件数 / 要素数) <= 1e-5 / IMPL = r > 4 が 1 件でも / それ以外 MID
constexpr double kRpPremiseMaxR = 2.0;
constexpr double kRpImplMinR    = 4.0;   // r がこれを「超える」要素が 1 件でもあれば IMPL
constexpr double kRpPremiseFrac = 1e-5;  // r > 1 の要素比率の上限

// RoPE 軸区間と latent grid の定数 (根拠)。
//   src/models/anima_rope.hpp:8-12  : head_dim=128 -> dim_h = dim_w = 42・dim_t = 44。全幅 128 = [t(22) h(21) w(21)] を 2 回並べた並び。
//   src/models/anima_rope.hpp:99-125: 前半 [0,64) を t(22) -> h(21) -> w(21) の順に書き、後半 [64,128) は前半の複製。
//   -> d%64 の区間: t = [0,22) / h = [22,43) / w = [43,64)。rotate_half のペアは d <-> d+64。
//   token 順 = (t,h,w) の C 順 flatten = ((t*H)+h)*W + w (anima_rope.hpp:11 と :104)。
//   S=4096 は T=1 x H=64 x W=64 (infer/anima_block.hpp の AnimaBlockDims・anima_rope_dit の既定引数)。
constexpr int kRopeHalf = 64;
constexpr int kRopeEndT = 22;  // d%64 < 22 が t 軸
constexpr int kRopeEndH = 43;  // 22 <= d%64 < 43 が h 軸・それ以上が w 軸
constexpr int kGridH    = 64;
constexpr int kGridW    = 64;

// FP16 の 1 ulp (正規数: 2^(floor(log2|x|)-10)・|x| < 2^-14 (0 を含む) は 2^-24)。非有限は inf。
inline double ulp16(double x)
{
    const double a = std::fabs(x);
    if (!std::isfinite(a))
    {
        return std::numeric_limits<double>::infinity();
    }
    if (a < std::ldexp(1.0, -14))
    {
        return std::ldexp(1.0, -24);
    }
    int e = 0;
    std::frexp(a, &e);  // a = m * 2^e (m in [0.5,1)) -> floor(log2 a) = e - 1
    return std::ldexp(1.0, e - 1 - 10);
}

inline double rope_pair_norm(double a, double b)
{
    return std::sqrt(a * a + b * b);
}

// r の分母側を渡す低水準版 (境界値 r=2 / r=4 のテスト用)。
inline double r_ratio(double abs_diff, double pair_norm, double y_sim)
{
    return abs_diff / (std::sqrt(2.0) * ulp16(pair_norm) + ulp16(y_sim));
}

// RoPE 軸 (0=t / 1=h / 2=w)。d は Dh 内の添字 (0..127)。
inline int rope_axis_of_d(int d)
{
    const int dd = d % kRopeHalf;
    return dd < kRopeEndT ? 0 : (dd < kRopeEndH ? 1 : 2);
}

struct RBin
{
    uint64_t n  = 0;  // この区分の要素数
    uint64_t g1 = 0;  // r > 1
    uint64_t g4 = 0;  // r > 4
};

// r の集計。偏り (head / d 前半後半 / RoPE 軸 / grid の t・h mod 8・w mod 8) は表示のみで閾値を持たない。
struct RStats
{
    uint64_t          n = 0, n_gt1 = 0, n_gt4 = 0;
    double            max_r = 0.0;
    std::vector<RBin> head, dhalf, axis, tpos, hmod, wmod;

    explicit RStats(int H = 16, int T = 1)
        : head(static_cast<size_t>(H)), dhalf(2), axis(3), tpos(static_cast<size_t>(T)), hmod(8), wmod(8)
    {
    }

    void add(double r, int h, int s, int d)
    {
        const int t  = s / (kGridH * kGridW);
        const int gh = (s / kGridW) % kGridH;
        const int gw = s % kGridW;
        RBin*     bins[6] = {&head[static_cast<size_t>(h)],
                             &dhalf[d >= kRopeHalf ? 1 : 0],
                             &axis[static_cast<size_t>(rope_axis_of_d(d))],
                             &tpos[static_cast<size_t>(std::min<int>(t, static_cast<int>(tpos.size()) - 1))],
                             &hmod[static_cast<size_t>(gh % 8)],
                             &wmod[static_cast<size_t>(gw % 8)]};
        ++n;
        for (RBin* b : bins)
        {
            ++b->n;
        }
        max_r = std::max(max_r, r);
        if (r > 1.0)
        {
            ++n_gt1;
            for (RBin* b : bins)
            {
                ++b->g1;
            }
        }
        if (r > kRpImplMinR)
        {
            ++n_gt4;
            for (RBin* b : bins)
            {
                ++b->g4;
            }
        }
    }
    double frac_gt1() const { return n ? static_cast<double>(n_gt1) / static_cast<double>(n) : 0.0; }
};

enum class RPrime
{
    Premise = 0,
    Mid     = 1,
    Impl    = 2,
};

inline const char* rprime_name(RPrime v)
{
    switch (v)
    {
    case RPrime::Premise:
        return "PREMISE";
    case RPrime::Mid:
        return "MID";
    case RPrime::Impl:
        return "IMPL";
    }
    return "IMPL";
}

// PREMISE=PASS / MID=HOLD / IMPL=FAIL。
inline Verdict rprime_verdict(RPrime v)
{
    return v == RPrime::Premise ? Verdict::Pass : (v == RPrime::Mid ? Verdict::Hold : Verdict::Fail);
}

// R' 判定。要素 0 件・max r が非有限は IMPL (黙って通さない)。
inline RPrime judge_rprime(const RStats& st)
{
    if (st.n == 0 || !std::isfinite(st.max_r) || st.n_gt4 > 0)
    {
        return RPrime::Impl;
    }
    if (st.max_r <= kRpPremiseMaxR && st.frac_gt1() <= kRpPremiseFrac)
    {
        return RPrime::Premise;
    }
    return RPrime::Mid;
}

// 1 要素の r (cpp は FP16 ビット列・sim は FP32 container)。どちらかが非有限なら、同じ非有限なら 0・それ以外は inf。
inline double r_element(uint16_t cpp_bits, float sim, double pair_norm)
{
    const float c = f16_to_f32(cpp_bits);
    if (!std::isfinite(c) || !std::isfinite(sim))
    {
        return ((std::isnan(c) && std::isnan(sim)) || c == sim) ? 0.0 : std::numeric_limits<double>::infinity();
    }
    return r_ratio(std::fabs(static_cast<double>(c) - static_cast<double>(sim)), pair_norm, static_cast<double>(sim));
}

// [H,S,Dh] の C++ (FP16 ビット列) と模擬 (FP32) から r を集計する。Dh は 128 (RoPE ペア距離 64) 固定。
inline RStats compute_r_stats(const uint16_t* cpp, const float* sim, int H, int S, int Dh)
{
    if (Dh != 2 * kRopeHalf)
    {
        throw std::invalid_argument("compute_r_stats: Dh は 128 固定");
    }
    RStats st(H, std::max(1, S / (kGridH * kGridW)));
    for (int h = 0; h < H; ++h)
    {
        for (int s = 0; s < S; ++s)
        {
            const size_t base = (static_cast<size_t>(h) * S + s) * Dh;
            for (int d = 0; d < kRopeHalf; ++d)
            {
                const double pn = rope_pair_norm(static_cast<double>(sim[base + d]), static_cast<double>(sim[base + d + kRopeHalf]));
                st.add(r_element(cpp[base + d], sim[base + d], pn), h, s, d);
                st.add(r_element(cpp[base + d + kRopeHalf], sim[base + d + kRopeHalf], pn), h, s, d + kRopeHalf);
            }
        }
    }
    return st;
}

// 偏り表示 (r > 1 が 1 件以上ある区分だけ。各区分 "番号:g1/g4(elem=要素の占有率 g1=r>1 件数の占有率)")。
// 要素の占有率と g1 の占有率を並べて偏りを読む (閾値は作らない)。
inline std::string format_r_bias(const RStats& st)
{
    auto cat = [&](const char* name, const std::vector<RBin>& bins) -> std::string
    {
        std::string o   = std::string(name) + "[";
        bool        any = false;
        for (size_t i = 0; i < bins.size(); ++i)
        {
            if (bins[i].g1 == 0)
            {
                continue;
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), "%s%zu:%llu/%llu(elem=%.3f,g1=%.3f)", any ? " " : "", i, static_cast<unsigned long long>(bins[i].g1),
                          static_cast<unsigned long long>(bins[i].g4), st.n ? static_cast<double>(bins[i].n) / static_cast<double>(st.n) : 0.0,
                          st.n_gt1 ? static_cast<double>(bins[i].g1) / static_cast<double>(st.n_gt1) : 0.0);
            o += buf;
            any = true;
        }
        return o + (any ? "]" : "-]");
    };
    return cat("head", st.head) + " " + cat("dhalf", st.dhalf) + " " + cat("axis(t/h/w)", st.axis) + " " + cat("t", st.tpos) + " " +
           cat("h%8", st.hmod) + " " + cat("w%8", st.wmod);
}

inline bool float_bits_equal(float a, float b)
{
    uint32_t x, y;
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}

// golden の RoPE 表の関係。全 s・d < 64 について [s,d] と [s,d+64] が bit 一致であること (cos / sin とも)。
//   rope_apply.cu:41-42 の回転規約は y_d = a*c0 - b*s0 / y_{d+h} = b*c1 + a*s1 (c0=cos[d], c1=cos[d+h], s0=sin[d], s1=sin[d+h])。
//   これが各ペアで直交回転 (ノルム保存・pair_norm が回転前後で共有できる前提) になるには c0 == c1 かつ s0 == s1 が要る。
//   diffusers の cat([emb]*2) 配置 (anima_rope.hpp:99) ならそうなる。返り値は不一致 (s,d) 対の数。
struct RopeTableRelations
{
    size_t cos_bad = 0;
    size_t sin_bad = 0;
};

inline RopeTableRelations check_rope_table_relations(const float* cos_tab, const float* sin_tab, int S, int Dh)
{
    RopeTableRelations r;
    const int          half = Dh / 2;
    for (int s = 0; s < S; ++s)
    {
        for (int d = 0; d < half; ++d)
        {
            const size_t i = static_cast<size_t>(s) * Dh + d;
            if (!float_bits_equal(cos_tab[i], cos_tab[i + half]))
            {
                ++r.cos_bad;
            }
            if (!float_bits_equal(sin_tab[i], sin_tab[i + half]))
            {
                ++r.sin_bad;
            }
        }
    }
    return r;
}

// t 軸 (d%64 < 22) が全 s で恒等 (cos == 1・sin == 0) でない要素数 (T=1 の格子で成り立つはずの確認・表示のみ)。
inline size_t count_rope_t_axis_nonidentity(const float* cos_tab, const float* sin_tab, int S, int Dh)
{
    size_t bad = 0;
    for (int s = 0; s < S; ++s)
    {
        for (int d = 0; d < Dh; ++d)
        {
            if (rope_axis_of_d(d) == 0)
            {
                const size_t i = static_cast<size_t>(s) * Dh + d;
                if (cos_tab[i] != 1.0f || sin_tab[i] != 0.0f)
                {
                    ++bad;
                }
            }
        }
    }
    return bad;
}

// slim manifest の layout 文字列 (scripts/dollma_anima_block_sim.py の _axes_of_golden_head) -> head 軸の並び。
enum class HeadLayout
{
    Unknown = 0,
    BHSD    = 1,  // [B,H,S,Dh]
    BSHD    = 2,  // [B,S,H,Dh]
};

inline HeadLayout parse_head_layout(const std::string& s)
{
    if (s == "B,H,S,Dh")
    {
        return HeadLayout::BHSD;
    }
    if (s == "B,S,H,Dh")
    {
        return HeadLayout::BSHD;
    }
    return HeadLayout::Unknown;
}

// B2' (D2): round16_RNE(y_f32out) と y_f16out の比較。f16out の y が全要素 FP16 表現可能 (FP32->FP16->FP32 往復で bit 不変・有限) であること。
// 非有限は「表現可能でない」と数える (y が非有限なら B2' でも通さない)。
inline size_t count_unrepresentable_f16(const float* a, size_t n)
{
    size_t k = 0;
    for (size_t i = 0; i < n; ++i)
    {
        if (!std::isfinite(a[i]) || !float_bits_equal(f16_to_f32(f32_to_f16_rne(a[i])), a[i]))
        {
            ++k;
        }
    }
    return k;
}

constexpr int kB2pMaxUlp = 1;

// 最大 <= 1 ulp かつ表現不可能 0 件。n = 0 は不合格。
inline bool judge_b2prime(const UlpStat& st, size_t n_unrepresentable)
{
    return st.n > 0 && st.max_ulp <= kB2pMaxUlp && n_unrepresentable == 0;
}

// y_f32out (FP32) と y_f16out (FP16 値を FP32 container) から B2' の統計を作る (round16_RNE(y_f32out) vs y_f16out)。
inline UlpStat b2prime_stat(const float* y_f32out, const float* y_f16out, size_t n, size_t& n_unrepresentable)
{
    n_unrepresentable = count_unrepresentable_f16(y_f16out, n);
    UlpStat st;
    st.n = n;
    for (size_t i = 0; i < n; ++i)
    {
        const uint16_t a = f32_to_f16_rne(y_f32out[i]);
        const uint16_t b = f32_to_f16_rne(y_f16out[i]);
        if (a != b)
        {
            ++st.mismatch;
            st.max_ulp = std::max(st.max_ulp, half_ulp_distance(a, b));
        }
    }
    return st;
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
    std::map<int, std::map<std::string, std::string>>        layout;         // block -> テンソル名 -> layout 文字列 (q/k_normed 等。無ければ無し)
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
            if (t.value().contains("layout") && t.value()["layout"].is_string())
            {
                m.layout[b][t.key()] = t.value()["layout"].get<std::string>();
            }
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
    std::vector<std::string> sub_lines;  // 行頭 "[info] ..." で別行に出す参考値 (旧 R / 旧 B2 など・合否に入れない)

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
