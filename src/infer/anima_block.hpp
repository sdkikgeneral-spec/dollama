#pragma once
// Anima DiT block (attn1 -> attn2 -> ff) の C++ 実装 (Anima A2-2 / H1)。
//
// 既存カーネル (src/kernels/*.cuh) を呼ぶだけのホスト層。新しい .cu は持たない。
// 演算順と丸め点の仕様は scripts/dollma_anima_block_sim.py の docstring (l.20-56) と実装 (Sim) が正本。
//   変調 : SiLU(embedded_timestep) -> linear_1 (256) -> linear_2 (6144) に temb を beta=1 で加算 (FP32・3 枝それぞれ)
//          m = [shift | scale | gate] (各 C)。ld = 3C のまま読む。
//   LN   : launch_ln_modulate_ld (FP32 残差 -> FP16 の h)
//   q/k/v: launch_gemm_fp16 (attn2 の k/v は ctx[512,1024] をホストで f32_to_f16_rne した FP16 から)
//   qk-norm: launch_rms_norm_rows_f16 (C=128・[S,H*Dh] のまま) -> split_heads_b -> RoPE (attn1 のみ・golden の cos/sin 表)
//   attention: launch_attention_fast (Dh128) -> merge_heads_b
//   枝の最終 GEMM: F32 = gemm_fp16_out_f32 + gated_residual_add_f32_ld / F16 = gemm_fp16 + _f16_ld
//   ff   : gemm_fp16 (8192) -> launch_gelu (erf) -> 最終 GEMM
//
// 通常の C++ ヘッダ (cuda_runtime.h / cuda_fp16.h のみ)。.cpp (C++20) からビルドする (anima_weights.hpp と同じ)。
// nvcc (.cu) からは見えないよう __CUDACC__ で隔離する。
//
// VRAM (算術): workspace は S=4096・C=2048 で約 250MB (< 300MB)。重みは AnimaWeights 側 (R-b① 実測 4.36GB)。

#ifndef __CUDACC__

#include "infer/anima_block_config.hpp"
#include "infer/anima_weights.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace dollama
{

struct AnimaBlockDims
{
    int   S        = 4096;  // 画像 token 数 (T=1 x H=64 x W=64)
    int   C        = 2048;  // hidden
    int   H        = 16;
    int   Dh       = 128;
    int   ctx_len  = 512;   // 条件 token 長 (zero pad 行込みの全長・mask なし)
    int   ctx_dim  = 1024;  // attn2 の k/v 入力幅
    int   ff       = 8192;
    int   lora     = 256;   // adaLN-LoRA rank
    float eps_ln   = 1e-6f;
    float eps_qk   = 1e-5f;
};

enum class AnimaBranch
{
    Attn1 = 0,
    Attn2 = 1,
    Ff    = 2,
};

// block へ渡すホスト側の条件入力 (呼び出し中だけ有効なポインタ)。forward ごとにデバイスへ上げる。
struct AnimaBlockCond
{
    const float* embedded_timestep = nullptr;  // [C] FP32 (golden dit_embedded_timestep_f32)
    const float* temb              = nullptr;  // [3C] FP32 (golden dit_temb_f32)
    const float* ctx               = nullptr;  // [ctx_len, ctx_dim] FP32 (ホストで f32_to_f16_rne して FP16 化)
    const float* rope_cos          = nullptr;  // [S, Dh] FP32 (teacher-forced では golden の dit_rope_cos_f32)
    const float* rope_sin          = nullptr;  // [S, Dh] FP32
};

// 1 枝ぶんのホスト写像。要求した枝だけが埋まる (taps を渡さなければ何も写さない)。
struct AnimaBranchTaps
{
    std::vector<float>    mod_m;      // 変調 m [3C] (chunk 前。shift = +0 / scale = +C / gate = +2C)
    std::vector<uint16_t> q_roped;    // attn1 のみ: RoPE 後 q の FP16 ビット列 [H, S, Dh] (Gate R の ulp 比較用)
    std::vector<uint16_t> k_roped;    // 同 k
    std::vector<float>    pv;         // attn のみ: attention 出力 (merge 後) [S, C] (FP16 値を FP32 へ)
    std::vector<float>    y;          // 枝の最終 GEMM 出力 [S, C] (F16 設定でも FP32 へ広げた値)
    std::vector<float>    gate_y;     // 自前 gate (m の gate chunk) x y [S, C] (積は double・FP32 へ丸め)
};

struct AnimaBlockTaps
{
    AnimaBranchTaps    br[3];
    std::vector<float> out;           // 実行後の残差ストリーム [S, C] FP32
};

class AnimaBlock
{
public:
    // weights は呼び出し側が寿命を持つ (参照のみ保持)。workspace をここで確保する (失敗は std::runtime_error)。
    AnimaBlock(const AnimaWeights& weights, const AnimaBlockConfig& cfg, const AnimaBlockDims& dims = AnimaBlockDims());
    ~AnimaBlock();
    AnimaBlock(const AnimaBlock&)            = delete;
    AnimaBlock& operator=(const AnimaBlock&) = delete;

    const AnimaBlockConfig& config() const { return cfg_; }
    const AnimaBlockDims&   dims() const { return dims_; }
    size_t                  workspace_bytes() const { return ws_bytes_; }

    // block 全体 (attn1 -> attn2 -> ff) を d_x ([S,C] FP32 デバイス・in/out) に対して実行する。taps は nullptr 可。
    void run(int block, const AnimaBlockCond& cond, float* d_x, AnimaBlockTaps* taps = nullptr);

    // 1 枝だけ実行する (isolated 入力用)。d_x は枝入力の残差 (in/out)。taps->br[branch] と taps->out を埋める。
    void run_branch(int block, AnimaBranch branch, const AnimaBlockCond& cond, float* d_x, AnimaBlockTaps* taps = nullptr);

private:
    struct Impl;
    void upload_cond(const AnimaBlockCond& cond);
    void exec_branch(int block, int br, float* d_x, AnimaBlockTaps* taps);

    const AnimaWeights& w_;
    AnimaBlockConfig    cfg_;
    AnimaBlockDims      dims_;
    size_t              ws_bytes_ = 0;
    Impl*               impl_     = nullptr;
};

}  // namespace dollama

#endif  // __CUDACC__
