#pragma once
// BF16 / FP16 変換と、BF16 重みの FP16 cast リスク計数 (ヘッダオンリー・純 C++・CUDA 不要)。
// Anima A2-P K5。計数の定義は scripts/dollma_check_anima_weight_range.py (A2-0) の
// tensor_range_stats と同一 (下記 Bf16RangeStats の各メンバに対応する式を併記)。

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace dollama
{

// bf16 (上位 16 bit) → f32。厳密 (下位 16 bit をゼロ詰め)。
inline float bf16_to_f32(uint16_t b)
{
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// f32 → f16 (IEEE binary16)。丸めは最近接偶数 (RNE)・オーバーフローは inf・
// サブノーマルも RNE (torch の .to(float16) と同じ挙動)。NaN は quiet NaN を返す。
inline uint16_t f32_to_f16_rne(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int      exp  = static_cast<int>((x >> 23) & 0xffu);
    const uint32_t man  = x & 0x7fffffu;

    if (exp == 0xff)
    {
        if (man == 0)
        {
            return static_cast<uint16_t>(sign | 0x7c00u);
        }
        return static_cast<uint16_t>(sign | 0x7e00u | (man >> 13));
    }
    const int e = exp - 127 + 15;  // half の指数 (バイアス 15)
    if (e >= 31)
    {
        return static_cast<uint16_t>(sign | 0x7c00u);  // 2^16 以上は inf
    }
    if (e >= 1)
    {
        uint32_t h   = (static_cast<uint32_t>(e) << 10) | (man >> 13);
        const uint32_t rem = man & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
        {
            ++h;  // 仮数の繰り上がりは指数へ伝播する (最大値の次は inf = 0x7c00)
        }
        return static_cast<uint16_t>(sign | h);
    }
    // half のサブノーマル域または 0 (e <= 0)。値 < 2^-25 は 0 に丸まる。
    if (e < -10)
    {
        return sign;
    }
    const uint32_t full  = man | 0x800000u;  // f32 が正規数なので暗黙の 1 を付ける (e<=0 でも exp>=1 ならここ)
    const int      shift = 14 - e;           // 14..24
    uint32_t h = full >> shift;
    const uint32_t rem  = full & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1u)))
    {
        ++h;  // 最大サブノーマル → 最小正規数への繰り上がりも自然に成立する
    }
    return static_cast<uint16_t>(sign | h);
}

// f16 → f32。厳密。
inline float f16_to_f32(uint16_t h)
{
    const float sign = (h & 0x8000u) ? -1.0f : 1.0f;
    const int   exp  = (h >> 10) & 0x1f;
    const int   man  = h & 0x3ff;
    if (exp == 0)
    {
        return sign * std::ldexp(static_cast<float>(man), -24);
    }
    if (exp == 31)
    {
        if (man == 0)
        {
            return sign * INFINITY;
        }
        return NAN;
    }
    return sign * std::ldexp(static_cast<float>(1024 + man), exp - 25);
}

// BF16 重みの FP16 cast リスク計数 (A2-0 の tensor_range_stats と同一定義)。
// 全て f32 に上げた値 f = bf16_to_f32(w) に対して数える:
//   numel          : 要素数
//   exact_zero     : f == 0 (±0)
//   nonfinite      : NaN / Inf
//   gt_fp16max     : 有限かつ |f| > 65504
//   subnormal      : 有限かつ 0 < |f| < 2^-14 (6.103515625e-05)。0 化される分も含む
//   zeroing        : 有限かつ 0 < |f| < 5.96e-08 (依頼の 0 化閾値。f32 比較)
//   cast_inf       : 有限 f が f32_to_f16_rne で inf になる
//   cast_zero      : f != 0 (有限) が f32_to_f16_rne で 0 (±0) になる
//   cast_inexact   : 有限 f について f16_to_f32(f32_to_f16_rne(f)) != f (cast_inf も含む)
struct Bf16RangeStats
{
    uint64_t numel        = 0;
    uint64_t exact_zero   = 0;
    uint64_t nonfinite    = 0;
    uint64_t gt_fp16max   = 0;
    uint64_t subnormal    = 0;
    uint64_t zeroing      = 0;
    uint64_t cast_inf     = 0;
    uint64_t cast_zero    = 0;
    uint64_t cast_inexact = 0;

    Bf16RangeStats& operator+=(const Bf16RangeStats& o)
    {
        numel += o.numel;
        exact_zero += o.exact_zero;
        nonfinite += o.nonfinite;
        gt_fp16max += o.gt_fp16max;
        subnormal += o.subnormal;
        zeroing += o.zeroing;
        cast_inf += o.cast_inf;
        cast_zero += o.cast_zero;
        cast_inexact += o.cast_inexact;
        return *this;
    }
};

constexpr float kFp16Max       = 65504.0f;
constexpr float kFp16MinNormal = 6.103515625e-05f;  // 2^-14
constexpr float kFp16Zeroing   = 5.96e-08f;

inline Bf16RangeStats bf16_range_stats(const uint16_t* w, size_t n)
{
    Bf16RangeStats s;
    s.numel = n;
    for (size_t i = 0; i < n; ++i)
    {
        const float f = bf16_to_f32(w[i]);
        if (f == 0.0f)
        {
            ++s.exact_zero;
        }
        if (!std::isfinite(f))
        {
            ++s.nonfinite;
            continue;
        }
        const float a = std::fabs(f);
        if (a > kFp16Max)
        {
            ++s.gt_fp16max;
        }
        if (a > 0.0f && a < kFp16MinNormal)
        {
            ++s.subnormal;
        }
        if (a > 0.0f && a < kFp16Zeroing)
        {
            ++s.zeroing;
        }
        const uint16_t h = f32_to_f16_rne(f);
        if ((h & 0x7fffu) == 0x7c00u)
        {
            ++s.cast_inf;
        }
        if (f != 0.0f && (h & 0x7fffu) == 0)
        {
            ++s.cast_zero;
        }
        if (f16_to_f32(h) != f)
        {
            ++s.cast_inexact;
        }
    }
    return s;
}

}  // namespace dollama
