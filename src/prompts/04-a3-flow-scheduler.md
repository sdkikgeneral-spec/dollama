# 04: flow scheduler (sigma 列・Euler・CFG)

状態: 保留 (01 の結果待ち)
結果: `result/04-a3-flow-scheduler.md`

## 目的

Anima の生成ループに要る、DiT 以外の計算を純 C++ で用意する。開発機だけで完結し、03 を待たずに進められる。

## 前提

- 正本は `scripts/dollma_dump_anima_golden.py` の `time_snr_shift` / `simple_sigmas` / `cfg_combine` / `denoised_from_pred` / `euler_step` (l.187-228)。sigma 列は diffusers_anima と差 0 を確認済み (`docs/anima-plan.md` §3.1)。
- 既存の `src/infer/scheduler.hpp` は SDXL 用 (epsilon 予測) で式が違う。流用も変更もしない。

計算式:

- `shift(t) = 3t / (1 + 2t)` (shift = 3.0)、`base[k] = shift((k+1)/1000)` (k = 0..999)
- `sigmas[i] = base[1000 - (1 + int(i * 1000 / steps))]` (i = 0..steps-1)、末尾に 0
- `pred = uncond + g * (cond - uncond)` (既定 g = 4.0)
- `denoised = x - sigma * pred`
- `x_next = x + (x - denoised) / sigma * (sigma_next - sigma)`。`sigma_next == 0` のときは `denoised` をそのまま返す

## やること

1. `src/infer/flow_scheduler.hpp` を新規作成 (ヘッダオンリー・CUDA 非依存・`namespace dollama`)。sigma 列の生成と、CFG 合成・denoised・Euler 1 step のホスト関数。`steps < 1`・`steps > 1000`・要素数の不一致は `std::invalid_argument`。
2. `src/tests/test_flow_scheduler.cpp` を新規作成し、`src/meson.build` に test 名 `flow_scheduler` で登録 (純 C++ の区画・`anima_rope` の隣)。

## やらないこと

- er_sde など他の sampler、`simple` 以外の schedule、img2img の途中開始、GPU 版。

## 合格条件

| 確認 | 条件 | 走る機械 |
|---|---|---|
| sigma 列 | `docs/logs/anima-a0/anima_golden_meta.json` の `sigmas` 31 個との最大差 ≤ 1e-6 (値はテストに埋め込む) | 開発機 |
| 列の性質 | 先頭 1.0・末尾 0・単調減少 (steps = 1, 4, 30) | 開発機 |
| CFG / denoised / Euler | 手計算した小さい例と差 ≤ 1e-6。最終 step は denoised と bit 一致 | 開発機 |
| 引数エラー | 不正な steps・要素数で例外 | 開発機 |
| 既存テスト | `meson test -C build` で新しい FAIL が無い | 開発機 |

正解データの latent を使った突合は 05 で行う (正解データは研究機にしかない)。

