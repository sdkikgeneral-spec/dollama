# 05: DiT 全 28 block の forward と 30 step の生成ループ

状態: 保留 (01 の結果待ち。着手は 03・04 の完了後)
結果: `result/05-a3-dit-forward.md`

## 目的

自作 DiT で noise から最終 latent までを通す。TE・adapter・VAE は正解データや既存の Python で代用できるので、A5 を待たずに「自作 DiT が絵になるか」を確かめられる。

## 前提

使う部品 (すべて既存):

- `src/infer/anima_block.hpp` の `AnimaBlock::run` (block 1 個分・残差は FP32 `[4096, 2048]`)
- `src/infer/anima_weights.hpp` の `AnimaWeights` (デバイス上 約 4.36GB)、名前は `src/models/anima_dit_names.hpp`
- `src/models/anima_rope.hpp` の `anima_rope_dit`
- `src/kernels/` の `ln_modulate` / `gemm` (`launch_gemm_f32_pure`・`launch_gemm_fp16_out_f32`) / `rms_norm_rows` (`_f32`)
- 04 の `src/infer/flow_scheduler.hpp`

block の外側の仕様 (構造の正本は `docs/anima-plan.md` §5・§6):

1. 入力 `[16,128,128]` に全零の 17ch 目 (padding mask) を足し、2×2 patch で `[4096, 68]` → `x_embedder.proj.1` で `[4096, 2048]`。
2. 時刻: timestep = sigma をそのまま渡す。`time_proj` (2048 次元・cos が先) → `embedded_timestep = RMSNorm(time_proj, eps 1e-6)`、`temb = linear_2(SiLU(linear_1(time_proj)))` (6144)。**全部 FP32** (既存の `launch_timestep_embedding` は FP16 出力なので使わない。ホストで計算してよい)。
3. 28 block を順に実行。条件は `[512, 1024]`。
4. 出口: `linear_2(linear_1(SiLU(embedded_timestep))) + temb[:4096]` を shift / scale に分け、`ln_modulate` → `final_layer.linear` (FP32 出力) → unpatchify。並びは `permute(0,7,1,6,2,4,3,5)` で、patch 化の逆順ではない。

正解データ: 研究機 `models/anima/golden/anima_io.safetensors` (FP32・seed 1234・30 step・CFG 4.0)。
使うキーは `x_step0` / `sigma_step0` / `sched_sigmas` / `{pos,neg}_adapter_out_512` / `dit_patch_embed_{in,out}` / `dit_time_proj` / `dit_temb` / `dit_embedded_timestep` / `dit_out_step0_{cond,uncond,cfg}` / `x_after_step0` / `traj_x_000`〜`030` / `latent_final` (いずれも末尾 `_f32`)。

合格の基準: **公式実装を BF16 で動かしたときの誤差**を物差しにする。FP32 との差が公式の BF16 実行以下なら、実用上同等と言える。物差しは `dollma_dump_anima_golden.py --dtype bf16` で作る (既存の機能・別の出力先に書く)。

## やること

1. `src/infer/anima_dit.{hpp,cpp}`: 上の 1〜4 をつなぐ `AnimaDit::forward(latent, sigma, ctx) → pred` (B=1・ホスト入出力)。新しい `.cu` は作らない。
2. `src/tests/test_anima_dit.cpp`: 正解データとの突合と 30 step ループ。最終 latent を safetensors に保存する。環境変数が未設定なら SKIP、設定済みで読めなければ FAIL。patch 化 / unpatchify は純 C++ の関数に分け、開発機でも走るテストを付ける。
3. 研究機: 物差し (BF16) を 1 回作る → 本走 1 回。
4. 自作の最終 latent を既存の Python VAE で復号し、正解の画像と並べた PNG を回収してユーザーに見せる。

## やらないこと

- 速度の最適化、cond / uncond の B=2 化、VRAM の削減、adapter・VAE・サーバーへの結線。
- block ごとの誤差の追い込み。

## 合格条件

e = 正解データ (FP32) との rel_l2。

| 確認 | 条件 | 走る機械 |
|---|---|---|
| patch 化 / unpatchify | 番号を振った入力で並びが仕様どおり | 開発機 |
| 入口 | patch_embed_out・time_proj・temb・embedded_timestep の e ≤ 1e-3 | 研究機 |
| step0 の出力 | cond・uncond・cfg の 3 つとも e(自作) ≤ e(公式 BF16) | 研究機 |
| 30 step | NaN / Inf なし。`latent_final` の e は自作・公式 BF16 の両方を表示 (合否なし) | 研究機 |
| 画像 | ユーザーが見て、正解と同じ絵と言えるか | ユーザー |

`latent_final` を合否にしないのは、30 step で小さな差が増幅され、値の大小が実装の正しさを表さなくなるため。

## 止まる条件

- step0 が不合格のとき: `traj_x` と入口の値から、入口・block・出口のどこで外れたかまでを同じ走行のログで示して止まる。
- block の構造を変えたくなったとき。

