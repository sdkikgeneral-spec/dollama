#pragma once
// Anima DiT block の設定 (Anima A2-2 / H1)。純 C++・CUDA 非依存・ヘッダオンリー。
//
// 枝出力 (attn1.to_out / attn2.to_out / ff down = 枝の最終 GEMM) の保存型だけを切り替える (2026-10-30 ユーザー決裁 ①):
//   F32 (既定) = launch_gemm_fp16_out_f32 -> gated_residual_add_f32_ld
//   F16        = launch_gemm_fp16         -> gated_residual_add_f16_ld
// 既定は F32。A5 で 1 枚生成が出たら既定を見直す (それまでは変えない)。
//
// 環境変数は入口 AnimaBlockConfig::from_env() だけが読む (DOLLAMA_ANIMA_BRANCH_OUT=f16|f32)。
// forward (anima_block.{hpp,cpp}) は config だけを見て env を読まない。
// 不正値は std::invalid_argument。黙って既定へ戻さない。

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace dollama
{

enum class BranchOut
{
    F32,
    F16,
};

inline const char* branch_out_name(BranchOut b)
{
    return b == BranchOut::F32 ? "f32" : "f16";
}

struct AnimaBlockConfig
{
    BranchOut branch_out = BranchOut::F32;

    // "f16" / "f32" (小文字のみ) を解釈する。それ以外 (空文字・大文字・余分な空白を含む) は std::invalid_argument。
    static BranchOut parse_branch_out(std::string_view s)
    {
        if (s == "f32")
        {
            return BranchOut::F32;
        }
        if (s == "f16")
        {
            return BranchOut::F16;
        }
        throw std::invalid_argument("DOLLAMA_ANIMA_BRANCH_OUT: 'f16' か 'f32' を指定する (指定値: '" + std::string(s) + "')");
    }

    // env の値 (未設定は nullptr) から config を作る。nullptr は既定 (F32)。テスト用に getenv から切り離してある。
    static AnimaBlockConfig from_env_value(const char* value)
    {
        AnimaBlockConfig c;
        if (value != nullptr)
        {
            c.branch_out = parse_branch_out(value);
        }
        return c;
    }

    // 唯一の env 入口。未設定なら既定 (F32)・設定済みで不正値なら std::invalid_argument。
    static AnimaBlockConfig from_env()
    {
        return from_env_value(std::getenv("DOLLAMA_ANIMA_BRANCH_OUT"));
    }
};

}  // namespace dollama
