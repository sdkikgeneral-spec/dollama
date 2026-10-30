// anima_rope.hpp (DiT / adapter の RoPE 表生成) 単体テスト。純 C++・CUDA 不要。
//
// 検査:
//   1. cos^2 + sin^2 = 1 (FP32 丸め込みで 2e-7 以内)
//   2. DiT: t 成分 (T=1) は恒等 (cos=1, sin=0)・後半 64 列は前半の複製・軸分割 t44/h42/w42 = 22/21/21 周波数
//   3. DiT: token 順 = h*W + w (w が最速)・各軸の先頭周波数 (freq_0 = 1) で cos(位置)・NTK θ_h = 1e4 * 4^(42/40)
//   4. DiT: 独立式 (log/exp 形式) との突合・既知値
//   5. adapter: Dh=64 の複製配置・既知値 (pos=1, i=0 -> cos(1), sin(1))
//   6. golden 突合 (任意): 環境変数 DOLLAMA_ANIMA_GOLDEN = golden safetensors のパス。
//        キー dit_rope_cos_f32 / dit_rope_sin_f32 (形状 [4096,128] 相当) だけを header から位置を引いて部分読みする
//        (8.79GB 全体は読まない)。未設定・ファイル無し・キー無しは [SKIP] (exit 0)。
//        max|diff| <= 1e-5 目安 (超過は WARN)・> 1e-4 は FAIL (=配置/θ の誤り疑い)。
#include "models/anima_rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using dollama::AnimaRopeTable;

namespace
{

int g_fail = 0;

void check(bool cond, const std::string& msg)
{
    if (!cond)
    {
        std::cerr << "[test_anima_rope] FAIL: " << msg << "\n";
        ++g_fail;
    }
}

constexpr double kPi = 3.14159265358979323846;

bool close(double a, double b, double tol)
{
    return std::fabs(a - b) <= tol;
}

void test_unit_circle()
{
    const AnimaRopeTable d = dollama::anima_rope_dit();
    const AnimaRopeTable a = dollama::anima_rope_adapter(512);
    double worst = 0.0;
    for (const AnimaRopeTable* t : {&d, &a})
    {
        for (size_t i = 0; i < t->cos.size(); ++i)
        {
            const double c = t->cos[i];
            const double s = t->sin[i];
            worst = std::max(worst, std::fabs(c * c + s * s - 1.0));
        }
    }
    check(worst <= 2e-7, "cos^2+sin^2 deviates by " + std::to_string(worst));
    std::cout << "[unit_circle] max|cos^2+sin^2-1| = " << worst << "\n";
}

void test_dit_layout()
{
    const int            H = 64, W = 64, Dh = 128;
    const AnimaRopeTable t = dollama::anima_rope_dit(1, H, W, Dh);
    check(t.S == 4096 && t.Dh == 128, "DiT table shape");
    check(t.cos.size() == 4096u * 128u && t.sin.size() == 4096u * 128u, "DiT table size");

    const dollama::AnimaRopeDims dims = dollama::anima_rope_dit_dims(128);
    check(dims.dim_t == 44 && dims.dim_h == 42 && dims.dim_w == 42, "axis split t44/h42/w42");

    // t 成分 (前半の先頭 22 列と複製の 64..85 列) は全 token で恒等
    double t_dev = 0.0;
    // 後半 = 前半の複製
    double dup_dev = 0.0;
    for (int row = 0; row < t.S; ++row)
    {
        const float* c = &t.cos[static_cast<size_t>(row) * Dh];
        const float* s = &t.sin[static_cast<size_t>(row) * Dh];
        for (int k = 0; k < 22; ++k)
        {
            t_dev = std::max(t_dev, std::fabs(static_cast<double>(c[k]) - 1.0));
            t_dev = std::max(t_dev, std::fabs(static_cast<double>(s[k])));
            t_dev = std::max(t_dev, std::fabs(static_cast<double>(c[64 + k]) - 1.0));
            t_dev = std::max(t_dev, std::fabs(static_cast<double>(s[64 + k])));
        }
        for (int k = 0; k < 64; ++k)
        {
            dup_dev = std::max(dup_dev, std::fabs(static_cast<double>(c[k]) - c[64 + k]));
            dup_dev = std::max(dup_dev, std::fabs(static_cast<double>(s[k]) - s[64 + k]));
        }
    }
    check(t_dev == 0.0, "t components must be identity (cos=1, sin=0) for T=1");
    check(dup_dev == 0.0, "second half must duplicate first half");
    std::cout << "[dit_layout] t identity dev=" << t_dev << " dup dev=" << dup_dev << "\n";

    // token 順 = h*W + w。freq_0 = 1 (θ^0) なので h 軸先頭列 (22) は cos(h)・w 軸先頭列 (43) は cos(w)
    for (int h : {0, 1, 5, 63})
    {
        for (int w : {0, 1, 7, 63})
        {
            const size_t row = static_cast<size_t>(h) * W + w;
            const float* c   = &t.cos[row * Dh];
            const float* s   = &t.sin[row * Dh];
            check(close(c[22], std::cos(static_cast<double>(h)), 1e-6), "h axis first col cos at (h,w)=" + std::to_string(h) + "," + std::to_string(w));
            check(close(s[22], std::sin(static_cast<double>(h)), 1e-6), "h axis first col sin");
            check(close(c[43], std::cos(static_cast<double>(w)), 1e-6), "w axis first col cos");
            check(close(s[43], std::sin(static_cast<double>(w)), 1e-6), "w axis first col sin");
        }
    }

    // NTK θ: h 軸の 2 番目の周波数 (i=1) = 1/θ_h^(2/42)・θ_h = 1e4 * 4^(42/40)。独立式 (exp/log) で検算。
    const double theta_h = 1e4 * std::exp(std::log(4.0) * 42.0 / 40.0);
    check(close(theta_h, 1e4 * std::pow(4.0, 1.05), 1e-6), "theta_h formula");
    check(theta_h > 4.28e4 && theta_h < 4.30e4, "theta_h ~ 4.29e4");
    const double f1 = std::exp(-std::log(theta_h) * 2.0 / 42.0);
    const double f20 = std::exp(-std::log(theta_h) * 40.0 / 42.0); // 最後 (i=20)
    {
        const int    h   = 37;
        const size_t row = static_cast<size_t>(h) * W + 11;
        const float* c   = &t.cos[row * Dh];
        const float* s   = &t.sin[row * Dh];
        check(close(c[23], std::cos(h * f1), 1e-6), "h axis i=1 cos");
        check(close(s[23], std::sin(h * f1), 1e-6), "h axis i=1 sin");
        check(close(c[22 + 20], std::cos(h * f20), 1e-6), "h axis i=20 cos");
        check(close(s[22 + 20], std::sin(h * f20), 1e-6), "h axis i=20 sin");
        // w 軸 i=20 (列 43+20 = 63)・w=11 (θ_w = θ_h)
        check(close(c[63], std::cos(11 * f20), 1e-6), "w axis i=20 cos");
        check(close(s[63], std::sin(11 * f20), 1e-6), "w axis i=20 sin");
    }

    // θ を (1e4 のまま) 間違えた場合に区別できること (NTK が効いている確認): i=20 の周波数は ~3.9e-5 vs ~1.55e-4 (4 倍) で別物
    const double f20_plain = std::exp(-std::log(1e4) * 40.0 / 42.0);
    check(f20_plain / f20 > 3.9 && f20_plain / f20 < 4.1, "NTK scaling must shrink the highest-index frequency by ~4x");
    std::cout << "[dit_layout] theta_h=" << theta_h << " f20(ntk)=" << f20 << " f20(plain)=" << f20_plain << "\n";
}

void test_adapter()
{
    const AnimaRopeTable a = dollama::anima_rope_adapter(512, 64, 1e4);
    check(a.S == 512 && a.Dh == 64, "adapter shape");
    // pos=0: cos=1 sin=0
    for (int k = 0; k < 64; ++k)
    {
        check(a.cos[k] == 1.0f && a.sin[k] == 0.0f, "adapter pos0 identity");
    }
    // pos=1: i=0 → freq 1 → cos(1), sin(1)・複製 (d と d+32 が同値)
    const float* c1 = &a.cos[64];
    const float* s1 = &a.sin[64];
    check(close(c1[0], std::cos(1.0), 1e-7) && close(s1[0], std::sin(1.0), 1e-7), "adapter pos1 i=0 known value");
    check(close(c1[32], c1[0], 0.0) && close(s1[32], s1[0], 0.0), "adapter duplication d <-> d+32");
    // pos=300, i=31 (最低周波数) の独立式
    const double f31 = std::exp(-std::log(1e4) * 62.0 / 64.0);
    const float* c300 = &a.cos[static_cast<size_t>(300) * 64];
    const float* s300 = &a.sin[static_cast<size_t>(300) * 64];
    check(close(c300[31], std::cos(300 * f31), 1e-6) && close(s300[31], std::sin(300 * f31), 1e-6), "adapter pos300 i=31");
    check(close(c300[63], c300[31], 0.0), "adapter dup at last index");
    // 既知値 1 つ: pos=1 の最低周波数 = 1e4^(-62/64) = 1.3335e-4 付近
    check(f31 > 1.3e-4 && f31 < 1.4e-4, "adapter lowest freq ~1.33e-4");
    (void)kPi;
    std::cout << "[adapter] lowest freq=" << f31 << " (expected ~1.3335e-4)\n";
}

// ---- golden 突合 (任意) ----
// safetensors ヘッダから指定キーのバイト範囲を引いて、その部分だけを読む (全体ロード不可: 8.79GB)。
bool read_tensor_f32(const std::string& path, const std::string& key, std::vector<float>& out,
                     std::vector<long long>& shape)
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
    const std::string needle = "\"" + key + "\":{";  // 値部の直前まで含めて __metadata__ 内の同名文字列に当たらないようにする
    const size_t      kp     = hdr.find(needle);
    if (kp == std::string::npos)
    {
        return false;
    }
    // このキーのオブジェクト範囲 ({ ... } は dtype/shape/data_offsets のみ = ネストなし)
    const size_t ob = hdr.find('{', kp);
    const size_t oe = hdr.find('}', ob);
    if (ob == std::string::npos || oe == std::string::npos)
    {
        return false;
    }
    const std::string obj = hdr.substr(ob, oe - ob + 1);
    if (obj.find("\"F32\"") == std::string::npos)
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
        size_t i = obj.find('[', p) + 1;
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
    shape = parse_list("\"shape\"");
    const std::vector<long long> off = parse_list("\"data_offsets\"");
    if (off.size() != 2 || off[1] <= off[0])
    {
        return false;
    }
    const size_t bytes = static_cast<size_t>(off[1] - off[0]);
    out.resize(bytes / 4);
    f.seekg(static_cast<std::streamoff>(8 + n + static_cast<uint64_t>(off[0])));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    return static_cast<bool>(f);
}

void test_golden()
{
    const char* env = std::getenv("DOLLAMA_ANIMA_GOLDEN");
    if (!env || !*env)
    {
        std::cout << "[golden] [SKIP] DOLLAMA_ANIMA_GOLDEN unset (golden 突合は研究機で後日)\n";
        return;
    }
    std::vector<float>     gc, gs;
    std::vector<long long> shc, shs;
    if (!read_tensor_f32(env, "dit_rope_cos_f32", gc, shc) || !read_tensor_f32(env, "dit_rope_sin_f32", gs, shs))
    {
        // DOLLAMA_ANIMA_GOLDEN が設定されているのに読めない (ファイル無し・キー無し・dtype/ヘッダ違い) は FAIL
        check(false, std::string("cannot read dit_rope_cos_f32 / dit_rope_sin_f32 from ") + env);
        return;
    }
    std::cout << "[golden] shape cos=[";
    for (size_t i = 0; i < shc.size(); ++i)
    {
        std::cout << (i ? "," : "") << shc[i];
    }
    std::cout << "] elements=" << gc.size() << "\n";
    const AnimaRopeTable t = dollama::anima_rope_dit(1, 64, 64, 128);
    if (gc.size() != t.cos.size() || gs.size() != t.sin.size())
    {
        check(false, "golden element count " + std::to_string(gc.size()) + " != table " + std::to_string(t.cos.size()));
        return;
    }
    double md = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < gc.size(); ++i)
    {
        const double dc = std::fabs(static_cast<double>(gc[i]) - t.cos[i]);
        const double ds = std::fabs(static_cast<double>(gs[i]) - t.sin[i]);
        if (std::max(dc, ds) > md)
        {
            md    = std::max(dc, ds);
            worst = i;
        }
    }
    std::cout << "[golden] max|diff| = " << md << " at flat index " << worst << " (row " << worst / 128 << ", col "
              << worst % 128 << ")\n";
    if (md > 1e-4)
    {
        check(false, "golden max|diff| > 1e-4 (配置 / θ の誤り疑い・A2-2 に進まない)");
    }
    else if (md > 1e-5)
    {
        std::cout << "[golden] WARN: max|diff| > 1e-5 (目安超過・FP32 の pow/outer 実装差を確認)\n";
    }
}

} // namespace

int main()
{
    test_unit_circle();
    test_dit_layout();
    test_adapter();
    test_golden();
    if (g_fail != 0)
    {
        std::cerr << "[test_anima_rope] FAILED (" << g_fail << ")\n";
        return 1;
    }
    std::cout << "[test_anima_rope] ALL PASSED\n";
    return 0;
}
