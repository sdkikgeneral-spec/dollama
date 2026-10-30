// Anima DiT block の C++ 実装 (Anima A2-2 / H1)。仕様は anima_block.hpp 冒頭と scripts/dollma_anima_block_sim.py。
// 既存カーネルを呼ぶだけ。新しい .cu は持たない。
#include "infer/anima_block.hpp"

#include "io/bf16.hpp"
#include "kernels/activation.cuh"
#include "kernels/attention.cuh"
#include "kernels/dit_misc.cuh"
#include "kernels/gated_residual_add.cuh"
#include "kernels/gemm.cuh"
#include "kernels/ln_modulate.cuh"
#include "kernels/rms_norm_rows.cuh"
#include "kernels/rope_apply.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace dollama
{

namespace
{

void check_cuda(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
    {
        throw std::runtime_error(std::string("AnimaBlock: CUDA error: ") + cudaGetErrorString(e) + " (" + what + ")");
    }
}

#define AB_CUDA(call) check_cuda((call), #call)

// デバイスバッファ (RAII)。
template <typename T>
struct DevBuf
{
    T*     p = nullptr;
    size_t n = 0;

    DevBuf() = default;
    DevBuf(const DevBuf&)            = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf()
    {
        if (p != nullptr)
        {
            cudaFree(p);
        }
    }

    void alloc(size_t count)
    {
        AB_CUDA(cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)));
        n = count;
    }
    size_t bytes() const { return n * sizeof(T); }
};

std::string wname(int block, const std::string& tail)
{
    return "blocks." + std::to_string(block) + "." + tail;
}

// 重みを numel 検査付きで引く (形状違いは黙って通さない)。
const __half* f16_weight(const AnimaWeights& w, const std::string& name, size_t numel)
{
    const AnimaDevTensor* t = w.find_f16(name);
    if (t == nullptr)
    {
        throw std::runtime_error("AnimaBlock: FP16 重みが無い: " + name);
    }
    if (t->numel != numel)
    {
        throw std::runtime_error("AnimaBlock: 重みの要素数が違う: " + name + " (" + std::to_string(t->numel) + " != " + std::to_string(numel) + ")");
    }
    return static_cast<const __half*>(t->ptr);
}

const float* f32_weight(const AnimaWeights& w, const std::string& name, size_t numel)
{
    const AnimaDevTensor* t = w.find_f32(name);
    if (t == nullptr)
    {
        throw std::runtime_error("AnimaBlock: FP32 重みが無い: " + name);
    }
    if (t->numel != numel)
    {
        throw std::runtime_error("AnimaBlock: 重みの要素数が違う: " + name + " (" + std::to_string(t->numel) + " != " + std::to_string(numel) + ")");
    }
    return static_cast<const float*>(t->ptr);
}

template <typename T>
void download(const T* d, size_t n, std::vector<T>& h)
{
    h.resize(n);
    AB_CUDA(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
}

void download_f16_as_f32(const __half* d, size_t n, std::vector<float>& h)
{
    std::vector<uint16_t> raw(n);
    AB_CUDA(cudaMemcpy(raw.data(), d, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    h.resize(n);
    for (size_t i = 0; i < n; ++i)
    {
        h[i] = f16_to_f32(raw[i]);
    }
}

// 枝ごとの変調 linear の on-disk 名 tail (名前表: anima_dit_names.hpp)。
const char* mod_tail(int br, int which)
{
    static const char* const t[3][2] = {
        {"adaln_modulation_self_attn.1.weight", "adaln_modulation_self_attn.2.weight"},
        {"adaln_modulation_cross_attn.1.weight", "adaln_modulation_cross_attn.2.weight"},
        {"adaln_modulation_mlp.1.weight", "adaln_modulation_mlp.2.weight"},
    };
    return t[br][which];
}

}  // namespace

struct AnimaBlock::Impl
{
    // 条件入力
    DevBuf<float>  emb;    // [C]
    DevBuf<float>  temb;   // [3C]
    DevBuf<__half> ctx16;  // [ctx_len, ctx_dim]
    DevBuf<float>  rcos;   // [S, Dh]
    DevBuf<float>  rsin;   // [S, Dh]
    // 変調
    DevBuf<float>  e;      // SiLU(emb) [C]
    DevBuf<float>  lora;   // [lora]
    DevBuf<float>  m[3];   // 各枝の変調 [3C]
    // 枝の作業領域
    DevBuf<__half> h;      // LN + 変調後 [S, C]
    DevBuf<__half> q, k, v;     // [max(S, ctx_len), C]
    DevBuf<__half> qh, kh, vh;  // head 分割後 [H, tokens, Dh]
    DevBuf<__half> ao;     // attention 出力 [H, S, Dh]
    DevBuf<__half> pv;     // merge 後 [S, C]
    DevBuf<float>  y32;    // 枝の最終 GEMM 出力 (F32 設定) [S, C]
    DevBuf<__half> y16;    // 同 (F16 設定) [S, C]
    DevBuf<__half> u;      // ff 中間 [S, ff]
};

AnimaBlock::AnimaBlock(const AnimaWeights& weights, const AnimaBlockConfig& cfg, const AnimaBlockDims& dims)
    : w_(weights), cfg_(cfg), dims_(dims)
{
    if (dims_.H * dims_.Dh != dims_.C)
    {
        throw std::invalid_argument("AnimaBlock: H*Dh != C");
    }
    impl_ = new Impl();
    try
    {
        const size_t S = dims_.S, C = dims_.C;
        const size_t Sk = static_cast<size_t>(std::max(dims_.S, dims_.ctx_len));
        impl_->emb.alloc(C);
        impl_->temb.alloc(3 * C);
        impl_->ctx16.alloc(static_cast<size_t>(dims_.ctx_len) * dims_.ctx_dim);
        impl_->rcos.alloc(S * dims_.Dh);
        impl_->rsin.alloc(S * dims_.Dh);
        impl_->e.alloc(C);
        impl_->lora.alloc(dims_.lora);
        for (auto& mb : impl_->m)
        {
            mb.alloc(3 * C);
        }
        impl_->h.alloc(S * C);
        impl_->q.alloc(Sk * C);
        impl_->k.alloc(Sk * C);
        impl_->v.alloc(Sk * C);
        impl_->qh.alloc(Sk * C);
        impl_->kh.alloc(Sk * C);
        impl_->vh.alloc(Sk * C);
        impl_->ao.alloc(S * C);
        impl_->pv.alloc(S * C);
        if (cfg_.branch_out == BranchOut::F32)
        {
            impl_->y32.alloc(S * C);
        }
        else
        {
            impl_->y16.alloc(S * C);
        }
        impl_->u.alloc(S * static_cast<size_t>(dims_.ff));
    }
    catch (...)
    {
        delete impl_;
        impl_ = nullptr;
        throw;
    }
    const Impl& im = *impl_;
    ws_bytes_ = im.emb.bytes() + im.temb.bytes() + im.ctx16.bytes() + im.rcos.bytes() + im.rsin.bytes() + im.e.bytes() + im.lora.bytes()
              + 3 * im.m[0].bytes() + im.h.bytes() + im.q.bytes() + im.k.bytes() + im.v.bytes() + im.qh.bytes() + im.kh.bytes()
              + im.vh.bytes() + im.ao.bytes() + im.pv.bytes() + im.y32.bytes() + im.y16.bytes() + im.u.bytes();
}

AnimaBlock::~AnimaBlock()
{
    delete impl_;
}

void AnimaBlock::upload_cond(const AnimaBlockCond& cond)
{
    if (cond.embedded_timestep == nullptr || cond.temb == nullptr || cond.ctx == nullptr || cond.rope_cos == nullptr || cond.rope_sin == nullptr)
    {
        throw std::invalid_argument("AnimaBlock: cond のポインタに nullptr がある");
    }
    Impl&        im = *impl_;
    const size_t C  = static_cast<size_t>(dims_.C);
    const size_t SD = static_cast<size_t>(dims_.S) * dims_.Dh;
    AB_CUDA(cudaMemcpy(im.emb.p, cond.embedded_timestep, C * sizeof(float), cudaMemcpyHostToDevice));
    AB_CUDA(cudaMemcpy(im.temb.p, cond.temb, 3 * C * sizeof(float), cudaMemcpyHostToDevice));
    AB_CUDA(cudaMemcpy(im.rcos.p, cond.rope_cos, SD * sizeof(float), cudaMemcpyHostToDevice));
    AB_CUDA(cudaMemcpy(im.rsin.p, cond.rope_sin, SD * sizeof(float), cudaMemcpyHostToDevice));
    // ctx はホストで FP16 (RNE) へ丸める (sim の ctx[R:f16] と同じ点)。
    const size_t          n = static_cast<size_t>(dims_.ctx_len) * dims_.ctx_dim;
    std::vector<uint16_t> c16(n);
    for (size_t i = 0; i < n; ++i)
    {
        c16[i] = f32_to_f16_rne(cond.ctx[i]);
    }
    AB_CUDA(cudaMemcpy(im.ctx16.p, c16.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
}

void AnimaBlock::run(int block, const AnimaBlockCond& cond, float* d_x, AnimaBlockTaps* taps)
{
    upload_cond(cond);
    for (int br = 0; br < 3; ++br)
    {
        exec_branch(block, br, d_x, taps);
    }
}

void AnimaBlock::run_branch(int block, AnimaBranch branch, const AnimaBlockCond& cond, float* d_x, AnimaBlockTaps* taps)
{
    upload_cond(cond);
    exec_branch(block, static_cast<int>(branch), d_x, taps);
}

void AnimaBlock::exec_branch(int block, int br, float* d_x, AnimaBlockTaps* taps)
{
    Impl&        im = *impl_;
    const int    S = dims_.S, C = dims_.C, H = dims_.H, Dh = dims_.Dh, L = dims_.ctx_len, Kc = dims_.ctx_dim;
    const size_t SC = static_cast<size_t>(S) * C;

    // ---- 変調: m = temb + linear_2(linear_1(SiLU(emb))) (FP32・beta=1 で temb を 1 回の丸めで加算) ----
    {
        const float* w1 = f32_weight(w_, wname(block, mod_tail(br, 0)), static_cast<size_t>(dims_.lora) * C);
        const float* w2 = f32_weight(w_, wname(block, mod_tail(br, 1)), static_cast<size_t>(3) * C * dims_.lora);
        launch_silu_f32_exact(im.emb.p, im.e.p, C);
        launch_gemm_f32_pure(im.e.p, w1, im.lora.p, 1, dims_.lora, C, 1.0f, 0.0f, true);
        AB_CUDA(cudaMemcpy(im.m[br].p, im.temb.p, static_cast<size_t>(3) * C * sizeof(float), cudaMemcpyDeviceToDevice));
        launch_gemm_f32_pure(im.lora.p, w2, im.m[br].p, 1, 3 * C, dims_.lora, 1.0f, 1.0f, true);
    }
    const float* d_shift = im.m[br].p;
    const float* d_scale = im.m[br].p + C;
    const float* d_gate  = im.m[br].p + 2 * C;

    // ---- LN + 変調 -> FP16 h ----
    launch_ln_modulate_ld(d_x, d_shift, d_scale, im.h.p, 1, S, C, 3 * C, dims_.eps_ln);

    // 枝の最終 GEMM + 残差更新 (入力 [S, K] FP16 -> y -> x += gate * y)
    auto final_gemm_and_residual = [&](const __half* d_in, int K, const __half* w_out)
    {
        if (cfg_.branch_out == BranchOut::F32)
        {
            launch_gemm_fp16_out_f32(d_in, w_out, im.y32.p, S, C, K, 1.0f, 0.0f, true);
            launch_gated_residual_add_f32_ld(d_x, d_gate, im.y32.p, 1, S, C, 3 * C);
        }
        else
        {
            launch_gemm_fp16(d_in, w_out, im.y16.p, S, C, K, 1.0f, 0.0f, false, true);
            launch_gated_residual_add_f16_ld(d_x, d_gate, im.y16.p, 1, S, C, 3 * C);
        }
    };

    if (br == 2)
    {
        const __half* w_up   = f16_weight(w_, wname(block, "mlp.layer1.weight"), static_cast<size_t>(dims_.ff) * C);
        const __half* w_down = f16_weight(w_, wname(block, "mlp.layer2.weight"), static_cast<size_t>(C) * dims_.ff);
        launch_gemm_fp16(im.h.p, w_up, im.u.p, S, dims_.ff, C, 1.0f, 0.0f, false, true);
        launch_gelu(im.u.p, im.u.p, S * dims_.ff);
        final_gemm_and_residual(im.u.p, dims_.ff, w_down);
    }
    else
    {
        const bool        self = (br == 0);
        const std::string pre  = self ? "self_attn." : "cross_attn.";
        const int         Sk   = self ? S : L;   // key / value の token 数
        const int         Kin  = self ? C : Kc;  // k / v 射影の入力幅
        const __half*     src  = self ? im.h.p : im.ctx16.p;
        const size_t      cq   = static_cast<size_t>(C) * C;
        const size_t      ckv  = static_cast<size_t>(C) * Kin;
        const __half*     wq   = f16_weight(w_, wname(block, pre + "q_proj.weight"), cq);
        const __half*     wk   = f16_weight(w_, wname(block, pre + "k_proj.weight"), ckv);
        const __half*     wv   = f16_weight(w_, wname(block, pre + "v_proj.weight"), ckv);
        const __half*     wo   = f16_weight(w_, wname(block, pre + "output_proj.weight"), cq);
        const __half*     wqn  = f16_weight(w_, wname(block, pre + "q_norm.weight"), static_cast<size_t>(Dh));
        const __half*     wkn  = f16_weight(w_, wname(block, pre + "k_norm.weight"), static_cast<size_t>(Dh));

        launch_gemm_fp16(im.h.p, wq, im.q.p, S, C, C, 1.0f, 0.0f, false, true);
        launch_gemm_fp16(src, wk, im.k.p, Sk, C, Kin, 1.0f, 0.0f, false, true);
        launch_gemm_fp16(src, wv, im.v.p, Sk, C, Kin, 1.0f, 0.0f, false, true);

        // qk-norm: [tokens, H*Dh] のまま幅 Dh の行として扱う (rows = tokens * H)。v には norm なし。
        launch_rms_norm_rows_f16(im.q.p, wqn, im.q.p, static_cast<long long>(S) * H, Dh, dims_.eps_qk);
        launch_rms_norm_rows_f16(im.k.p, wkn, im.k.p, static_cast<long long>(Sk) * H, Dh, dims_.eps_qk);

        launch_split_heads_b(im.q.p, im.qh.p, 1, S, H, Dh);
        launch_split_heads_b(im.k.p, im.kh.p, 1, Sk, H, Dh);
        launch_split_heads_b(im.v.p, im.vh.p, 1, Sk, H, Dh);

        if (self)
        {
            // RoPE は attn1 のみ・qk-norm の後 (teacher-forced なので golden の表を使う)。
            launch_rope_apply_f16(im.qh.p, im.rcos.p, im.rsin.p, 1, H, S, Dh, Dh / 2);
            launch_rope_apply_f16(im.kh.p, im.rcos.p, im.rsin.p, 1, H, S, Dh, Dh / 2);
            if (taps != nullptr)
            {
                AB_CUDA(cudaDeviceSynchronize());
                const size_t n = static_cast<size_t>(H) * S * Dh;
                download(reinterpret_cast<const uint16_t*>(im.qh.p), n, taps->br[br].q_roped);
                download(reinterpret_cast<const uint16_t*>(im.kh.p), n, taps->br[br].k_roped);
            }
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
        launch_attention_fast(im.qh.p, im.kh.p, im.vh.p, im.ao.p, 1, H, S, Sk, Dh, scale);
        launch_merge_heads_b(im.ao.p, im.pv.p, 1, S, H, Dh);

        if (taps != nullptr)
        {
            AB_CUDA(cudaDeviceSynchronize());
            download_f16_as_f32(im.pv.p, SC, taps->br[br].pv);
        }
        final_gemm_and_residual(im.pv.p, C, wo);
    }

    AB_CUDA(cudaDeviceSynchronize());

    if (taps != nullptr)
    {
        AnimaBranchTaps& t = taps->br[br];
        download(im.m[br].p, static_cast<size_t>(3) * C, t.mod_m);
        if (cfg_.branch_out == BranchOut::F32)
        {
            download(im.y32.p, SC, t.y);
        }
        else
        {
            download_f16_as_f32(im.y16.p, SC, t.y);
        }
        t.gate_y.resize(SC);
        const float* g = t.mod_m.data() + 2 * C;
        for (int s = 0; s < S; ++s)
        {
            for (int c = 0; c < C; ++c)
            {
                const size_t i = static_cast<size_t>(s) * C + c;
                t.gate_y[i]    = static_cast<float>(static_cast<double>(g[c]) * static_cast<double>(t.y[i]));
            }
        }
        download(d_x, SC, taps->out);
    }
}

}  // namespace dollama
