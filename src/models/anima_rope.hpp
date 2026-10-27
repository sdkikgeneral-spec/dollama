#pragma once
// Anima (Cosmos-Predict2 2B DiT + LLM adapter) の RoPE cos/sin 表生成 (純ホスト・STL のみ・ヘッダオンリー)
//
// 計算はすべて double。返す表は FP32 (kernels/rope_apply.cuh の launch_rope_apply_f16 へ
// そのまま渡せる [S, Dh] 全幅表 = diffusers と同じく前半・後半が複製された配置)。
//
// DiT (diffusers CosmosRotaryPosEmbed 相当・docs/anima-plan.md §6):
//   hidden_size(head_dim)=128 → dim_h = dim_w = 128/6*2 = 42 (整数除算)・dim_t = 128-42-42 = 44
//   θ_h = θ_w = 1e4 * rope_scale^(dim/(dim-2)) = 1e4 * 4^(42/40)  (rope_scale = (t,h,w) = (1,4,4)・NTK 方式)
//   θ_t = 1e4 * 1^(44/42) = 1e4
//   各軸の周波数: freq_i = 1 / θ^(2i/dim)   (i = 0 .. dim/2-1)
//   角度 = 位置 * freq_i。位置は t/h/w の格子座標 (0 起点・fps 指定なし)。
//   1 token の全幅 128 = [t(22) h(21) w(21)] を 2 回並べた並び = [t h w t h w]
//   (diffusers: torch.cat([emb_t, emb_h, emb_w] * 2, dim=-1))。rotate_half は d <-> d+64 ペア。
//   token 順は (t, h, w) の C 順 flatten = ((t*H)+h)*W + w。
//   T=1 では t 位置は常に 0 → t 成分は cos=1 / sin=0 (恒等)。
//
// adapter (LLM adapter・Llama 型):
//   freq_i = 1 / 1e4^(2i/Dh) (i = 0 .. Dh/2-1)・角度 = pos * freq_i・全幅 Dh = [freqs, freqs] の複製・pos = 0..S-1。
//   Dh=64 → rotate_half は d <-> d+32 ペア。
//
// 配置の確定は研究機の golden (`dit_rope_cos_f32` / `dit_rope_sin_f32`) との突合で行う
// (tests/test_anima_rope.cpp・環境変数 DOLLAMA_ANIMA_GOLDEN)。
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace dollama
{

// [S, Dh] row-major の cos/sin 表 (FP32)。
struct AnimaRopeTable
{
    int                S  = 0;
    int                Dh = 0;
    std::vector<float> cos;
    std::vector<float> sin;
};

// DiT の軸分割 (head_dim=128 なら t44 / h42 / w42)。
struct AnimaRopeDims
{
    int dim_t = 0;
    int dim_h = 0;
    int dim_w = 0;
};

inline AnimaRopeDims anima_rope_dit_dims(int head_dim)
{
    if (head_dim <= 0 || (head_dim % 2) != 0)
    {
        throw std::invalid_argument("anima_rope_dit_dims: head_dim must be positive and even");
    }
    AnimaRopeDims d;
    d.dim_h = head_dim / 6 * 2;
    d.dim_w = head_dim / 6 * 2;
    d.dim_t = head_dim - d.dim_h - d.dim_w;
    return d;
}

// 1 軸分の周波数 (dim/2 本)。theta は NTK 補正済みの値。
inline std::vector<double> anima_rope_axis_freqs(int dim, double theta)
{
    std::vector<double> f(static_cast<size_t>(dim / 2));
    for (int i = 0; i < dim / 2; ++i)
    {
        const double e = static_cast<double>(2 * i) / static_cast<double>(dim);
        f[static_cast<size_t>(i)] = 1.0 / std::pow(theta, e);
    }
    return f;
}

// DiT 用の表を生成する。S = T*H*W (patch 後の token 数)・Dh = head_dim (既定 128)。
// rope_scale_{t,h,w} は diffusers の rope_scale (Anima = 1, 4, 4)。
inline AnimaRopeTable anima_rope_dit(int T = 1, int H = 64, int W = 64, int head_dim = 128,
                                     double rope_scale_t = 1.0, double rope_scale_h = 4.0,
                                     double rope_scale_w = 4.0, double base_theta = 1e4)
{
    if (T <= 0 || H <= 0 || W <= 0)
    {
        throw std::invalid_argument("anima_rope_dit: T/H/W must be positive");
    }
    const AnimaRopeDims d = anima_rope_dit_dims(head_dim);
    // NTK 係数: scale^(dim/(dim-2))
    const double theta_t = base_theta * std::pow(rope_scale_t, static_cast<double>(d.dim_t) / (d.dim_t - 2));
    const double theta_h = base_theta * std::pow(rope_scale_h, static_cast<double>(d.dim_h) / (d.dim_h - 2));
    const double theta_w = base_theta * std::pow(rope_scale_w, static_cast<double>(d.dim_w) / (d.dim_w - 2));
    const std::vector<double> ft = anima_rope_axis_freqs(d.dim_t, theta_t);
    const std::vector<double> fh = anima_rope_axis_freqs(d.dim_h, theta_h);
    const std::vector<double> fw = anima_rope_axis_freqs(d.dim_w, theta_w);

    AnimaRopeTable tab;
    tab.S  = T * H * W;
    tab.Dh = head_dim;
    tab.cos.resize(static_cast<size_t>(tab.S) * head_dim);
    tab.sin.resize(static_cast<size_t>(tab.S) * head_dim);

    const int half = head_dim / 2; // = dim_t/2 + dim_h/2 + dim_w/2 (22+21+21 = 64)
    for (int t = 0; t < T; ++t)
    {
        for (int h = 0; h < H; ++h)
        {
            for (int w = 0; w < W; ++w)
            {
                const size_t row = ((static_cast<size_t>(t) * H) + h) * W + w;
                float*       c   = tab.cos.data() + row * head_dim;
                float*       s   = tab.sin.data() + row * head_dim;
                int          k   = 0; // 前半 [0, half) の書き込み位置
                for (size_t i = 0; i < ft.size(); ++i, ++k)
                {
                    const double a = static_cast<double>(t) * ft[i];
                    c[k] = static_cast<float>(std::cos(a));
                    s[k] = static_cast<float>(std::sin(a));
                }
                for (size_t i = 0; i < fh.size(); ++i, ++k)
                {
                    const double a = static_cast<double>(h) * fh[i];
                    c[k] = static_cast<float>(std::cos(a));
                    s[k] = static_cast<float>(std::sin(a));
                }
                for (size_t i = 0; i < fw.size(); ++i, ++k)
                {
                    const double a = static_cast<double>(w) * fw[i];
                    c[k] = static_cast<float>(std::cos(a));
                    s[k] = static_cast<float>(std::sin(a));
                }
                // 後半は前半の複製 ([t h w] * 2)
                for (int j = 0; j < half; ++j)
                {
                    c[half + j] = c[j];
                    s[half + j] = s[j];
                }
            }
        }
    }
    return tab;
}

// adapter 用の表 (Llama 型: freqs を 2 回並べる)。pos = 0..S-1。
inline AnimaRopeTable anima_rope_adapter(int S, int Dh = 64, double theta = 1e4)
{
    if (S <= 0 || Dh <= 0 || (Dh % 2) != 0)
    {
        throw std::invalid_argument("anima_rope_adapter: S > 0 and even Dh > 0 required");
    }
    const std::vector<double> f = anima_rope_axis_freqs(Dh, theta);
    AnimaRopeTable            tab;
    tab.S  = S;
    tab.Dh = Dh;
    tab.cos.resize(static_cast<size_t>(S) * Dh);
    tab.sin.resize(static_cast<size_t>(S) * Dh);
    const int half = Dh / 2;
    for (int p = 0; p < S; ++p)
    {
        float* c = tab.cos.data() + static_cast<size_t>(p) * Dh;
        float* s = tab.sin.data() + static_cast<size_t>(p) * Dh;
        for (int i = 0; i < half; ++i)
        {
            const double a = static_cast<double>(p) * f[static_cast<size_t>(i)];
            c[i] = c[half + i] = static_cast<float>(std::cos(a));
            s[i] = s[half + i] = static_cast<float>(std::sin(a));
        }
    }
    return tab;
}

} // namespace dollama
