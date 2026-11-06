# Anima 自作実装トラック (A 系) 台帳

> 本書は Anima トラックの状態の正本。数値はすべて研究機の生ログ (`docs/logs/anima-a0/`・`docs/logs/anima-a1/`・`docs/logs/anima-a2/`) から転記した。
> ログに無い解釈は「推測」と明記する。計画本文 (承認済) は開発機の plan ファイル (`~/.claude/plans/sequential-exploring-haven.md`
> の「Anima A2」節・「A0/A1 完了・参照用」節) だが**版管理外**なので、**計画のうち本書に転記した範囲が正本**。
> 新設 2026-10-23 (A2-3 の前半・record-writer)。

## 1. 目的と位置づけ

- **2026-10-22 ユーザー決裁**: Anima を**研究トラックとして採用**。**出荷既定は SDXL (`illustrious-xl`) のまま**
  (`DOLLAMA_BACKEND` 既定 "sdxl" 不変・既定の切替は別決裁)。Anima は明示選択時のみ動かす計画。
- **採用の根拠はユーザーの目視** (E-4 の contact sheet)。E-4 の定量値 (soft recall 等) ではない
  (`docs/image-quality-plan.md` E-4 節「Anima (characterization のみ・判定なし)」と同旨。seed 間 sd が SDXL 系より小さく、
  平均の高さを画質の優位と読まない)。
- Anima は SDXL ではない (Cosmos-Predict2 2B ベースの DiT + Qwen3 0.6B TE + Qwen-Image VAE + llm_adapter)。
  自作 C++/CUDA/OV で新規実装し、芯 (全 HW 協調) に沿って **tokenizer = CPU / TE = NPU / adapter・DiT・VAE = RTX5080 /
  matting = iGPU** を目指す (置き場は案。A5 で確定)。
- ライセンス: CircleStone Labs Non-Commercial License v1.2 + NVIDIA Open Model License。個人研究で研究利用可
  (`THIRD_PARTY_NOTICES.md` §2 の Anima 行)。

## 2. 段一覧 (状態は 2026-10-27 時点・A1 行と A2 行の A2-P R-a / R-b0 / R-b0b / 波 2・P6・R-b①・R-b② 分と枝出力・uncond 標本の決裁のみ 2026-10-30 追記・A2 行の A2-2 結果と診断段のみ 2026-11-06 追記)

| 段 | 内容 | 状態 |
|---|---|---|
| A0 | 参照 golden ダンプ (FP32) + 活性値表 + VAE conv3d→conv2d 検証 | ✅ 完了 (研究機実走 2026-10-22/23・スクリプト `b605f2a`・ログ `30a7a61`) |
| A1 | Qwen3 TE の OV IR 変換 + NPU/iGPU/CPU ベンチ + tokenizer 変換 | ✅ 完了 (2026-10-30)。変換・ベンチは 2026-10-22/23 (同上)。C++ グルー (`anima_text_tokenizer.hpp`・`qwen3_encoder.hpp`) と test_anima_te は `0c97dc5`・`c33ce9b` で実装し、研究機 (HEAD `c33ce9b`) で T1〜T4 PASS・meson test 63/63 OK (§4.4)。**A5 へ送る残件あり** (改行の扱い・n==L の拒否・L=64・NPU→CPU 退避・空 prompt の C++ 経路の突合 = §4.4「残件」)。旧記述「C++ グルー・test_anima_te は未着手 (計画上は A1 に含む)。グルーは A2 計画に含まれず未割当」は 2026-10-30 にユーザーが A2 と並行で進めると決めて解消 (依頼者申告・計画ファイルは repo 外) |
| A2 | DiT 部品カーネル (A2-0 → A0' ∥ A2-1 → A2-2 → A2-3) | **A2 計画 = 2026-10-23 ユーザー承認** (依頼者申告・承認の一次記録は repo 外)。**A2-0 / A0' / A2-1 は研究機実走済 (2026-10-27・§5.1)**・A2-0 の期待「0 化 0 件」は未充足。**A2-2 は未着手** (parity ハーネス未実装・A2-2 計画自体は 10-23 承認済みだが、2026-10-27 の A2 レビュー (§5.2) で物差し・部品の不足が指摘されたため (部品不足はソース確認済み・物差しの不足はレビューの算術 + 推測 + 判断)、先に準備段 A2-P (§5.3・2026-10-27 承認・実装中) を行い、その後ハーネス設計案をユーザーに提示してから着手)。A2-P のうち R-a (P1 物差し・P2 名前対応表の研究機実走) は済 = P1 FP32 恒等式 PASS・P2 685/685 bit 一致 PASS・P6 は「要」と判定され未実施 (§5.3「結果」・スクリプト `ef510d9`・ログ `93ece21`)。R-b の途中確認 R-b0 (K1〜K4・K6 = `8b1f92c` のビルド + meson test) は済 = 62 本中 OK 61 / FAIL 1 (groupnorm の multi-block 帯域ゲート 244.173 < 300 GB/s・単独再実行は OK)・K 部品の test は全 OK・K6 の golden 突合は別走で合格 (golden_a2 / golden の 2 本とも max\|diff\| 2.08616e-06 ≤ 目安 1e-5)。ただし K2 の「B=1 旧口と新口 bit 一致」は R-b0 時点では自己比較で未検証だった → コードレビュー指摘の是正 3 本 (`e839f7b`・`89aaa9f`・`c777281`) 後の再実走 R-b0b で 7c9462e 凍結カーネルとの bit 一致を検証済み・meson test 62/62 OK・**R-b は未完了** (§5.3「結果」R-b0 / R-b0b・ログ `docs/logs/anima-a2/prep/rb0/`・`rb0b/`)。本書 = A2-3 の前半。 → 2026-10-30 追記: 波 2 (`0fda0b2` P6 用・`6848b21` K5・`c547487` P3〜P5) を実装し研究機で実走 = **P6**: step0 cond の in-graph 最大がオフライン値と一致・全体の最大 216.7466 は **step0 uncond** (A2-2 の標本 = step0 cond はこの入力を含まない・uncond を標本に足すか (P6 の副産物 golden の追加) は**ユーザー決裁で未決**・§5.3「結果」P6) / **R-b①** (HEAD `6848b21`): meson test 66/66 OK・K5 実重み件数 (全体値) が A2-0 と一致 / **R-b②** (HEAD `c547487`・CPU): P3 ① ② PASS (両案とも全 12 枝)・P4 PASS・P5 slim VALID。 **A2-P の作業は完了** (§5.3 冒頭と「結果」末尾の完了判断)。上の「R-b は未完了」「実装中」は当時の記録。**未決の決裁 (ユーザー) = 枝出力 FP16 / FP32 の決定・P6 の uncond 標本を A2-2 に含めるか**・次 = A2-2 ハーネス設計案の提示 (A2-2 は未着手のまま)。 → 2026-10-30 ユーザー決裁 2 件 (ユーザーがメインセッションに直接回答・依頼者申告・一次記録は repo 外): ① **枝出力は FP16 / FP32 を設定で切り替え可能にし、既定は FP32 (scheme_f32out)**・A5 で 1 枚生成が出たら両設定で画質・速度を比べて既定を見直す ② **step0 uncond を A2-2 の標本に含める** (新 golden `models/anima/golden_a2u/` を正典に追加・既存は置き換えない)。A2-2 ハーネス設計案も同日ユーザー承認 (依頼者申告・計画ファイルは repo 外)。詳細は §5.3「決裁点」の 2 つ目の注記。上の「未決の決裁 = …」「次 = 設計案の提示」は当時の記録。A2-2 は承認済み・着手 (A2-2 の実装は HEAD `4e24cc7` (git 管理下) には無い・作業ツリーの未 commit 変更は対象外) → 2026-11-06 追記: A2-2 の実装は `7d1d53d` (U0)・`9787718` (H1) で commit 済み・研究機実走ログは `5ad9057`。U1 (uncond 標本) は全項目 PASS (ruler cond は失敗 2 回 (引数のパス区切りの差で exit 1・no-op で exit 2) の後 3 回目で成功)。H2 は parity **32 組すべて FAIL** (ゲート A・M は全 32 組で PASS (FAIL・HOLD 0 件)・B1 は HOLD 2 組・他の 30 組は PASS・B2 FAIL 5 組・R 全組 FAIL) で停止規則により停止。2026-11-06 ユーザー決裁 D1〜D4 (依頼者申告) でゲート R・B2 を置換 (閾値を緩めたのではない・A / M / B1 は不変) し、**A2-2 診断段** (S1 test 側改修 → S2 別主体レビュー → S3 研究機 1 走行 → S4 判読してユーザーへ案) へ。A2-2 は未完了・原因は未切り分け。詳細は §5.4。上の「A2-2 の実装は HEAD `4e24cc7` には無い」は当時の記録 |
| A3 | DiT 全段 + adapter + flow sampler (`anima_dit.cu`・`flow_scheduler.hpp`) | 未着手。**A3 以降は計画未承認** (A2-2 の結果を見て再提示する想定) |
| A4 | VAE decoder (`anima_vae.cu`・conv2d 畳み込み版) | 未着手 |
| A5 | backend 結線 (`AnimaBackend`・`DOLLAMA_BACKEND=anima` / `--preset anima-base` のみ・既定 SDXL 不変) + 研究機 e2e | 未着手 |
| A6 | 記録 (roadmap・CLAUDE.md 計測表) | 未着手 (本書の新設は A2-3 側で前倒し) |

- A2 のコード (A2-0 / A0' / A2-1) は `7c9462e` で入った。研究機実走 (2026-10-27・HEAD `7c9462e`) の結果は §5.1・ログ一覧は `docs/logs/anima-a2/README.md`。

## 3. A0 結果 — 参照 golden (研究機・2026-10-22/23)

**条件** (`anima_golden_meta.json`): `anima-base-v1.0`・prompt p2 (E-1 の「手・小物」)・seed 1234・1024²
(latent `[1,16,1,128,128]`)・30 step・Euler (CONST / rectified flow・split CFG)・sigma schedule simple・shift 3.0・CFG 4.0・
**FP32** (`fp32_precision=ieee`)・torch 2.11.0+cu128 / diffusers 0.38.0 / transformers 5.0.0・token 数 pos qwen 41 / t5 40・neg qwen 37 / t5 42。
★E-4 (er_sde・seed 1000-1003・bf16) とは画像を直接比較できない (meta の `comparability_note`)。
golden 本体 (`models/anima/golden/anima_io.safetensors`・613.8MB・166 tensor) は研究機の gitignore 下。

### 3.1 ゲート (FAIL で exit 1)

| ゲート | 値 (CUDA FP32 30step・`full1.log`) | 値 (CPU 1step・`cpu1.log`) | 閾値 |
|---|---|---|---|
| sigma_selfcheck (自前 simple sigmas vs diffusers_anima) | 0.0 | 0.0 | 1e-6 |
| vae_conv2d_max_diff (causal conv3d → conv2d 置換 decode) | 0.0 | 3.25e-5 | 1e-4 |
| vae_time_conv_calls (T=1 decode での time_conv 呼出) | 0 | 0 | 0 |
| b0_ctx_equals_pos_adapter_out | True | True | True |
| denoised_step0_vs_diffusers_anima (手書き vs `_predict_denoised_const`) | 0.0 | 0.0 | 1e-5 |

全 PASS (CUDA は `full1`・`full2`・`full3_vram` の 3 走とも全 PASS)。VAE conv2d 版の u8 不一致率は CUDA 0.0 / CPU 9.85e-6。

### 3.2 決定性

- **同一プロセス 2 回**: BIT-EXACT (`full1.log`「決定性: BIT-EXACT」・meta `determinism.mode = same-process-2runs`)。
- **プロセス跨ぎ**: `golden` (full1) vs `golden_b` (full2) で **166/166 tensor BIT-EXACT** (`compare.log`)。
- 注: `anima_io.safetensors` の**ファイル** sha256 は 3 走で異なる (`a8ba837b…` / `32158d80…` / `5d8067f8…`) が、
  tensor 比較は一致している。ファイル差の原因はログに無い (safetensors ヘッダの metadata 差と**推測**・未確認)。
  `golden_c` (full3) は tensor 比較をしていない。

### 3.3 VRAM・時間 (参考)

- VRAM: **used ピーク 11653 MiB** (`full3_vram.log` 走行・`vram.txt`。他プロセス分 ~526 MiB を含む GPU 全体の used と読める記載だが、
  採取方法はログに書かれていない)。FP32・hook 付きダンプの値であり、自作実装の VRAM 見積りには使わない。
- 時間 (`full1`・`timing_sec`): ロード 212.5s (2 回目以降の走行は 9.4〜12.4s)・step 1 = 24.4s / step 2〜29 = 1.59〜1.60s / step 30 = 20.5s・
  VAE decode 6.8s (元) / 0.43s (conv2d 版)。CPU 1step は 71.7s。
  step 1 と 30 が長いのは、活性値キーが `step0_*` / `last_*` を持つ (= その step で tensor 捕捉をする) ためと**推測**。
  VAE の 6.8s / 0.43s も実行順・warm 状態の記載が無く、**速度比較に使わない**。いずれも FP32・hook 付きで、性能値ではない。

### 3.4 活性値表 (全 30 step の running max・`allsteps/*`)

FP16 上限 65504。グループ判定 (meta `fp16_summary_by_group`): **TE / adapter / VAE = 「全段 FP16 余裕 4 倍以上」・DiT = 「FP16 不可の段あり」**。

| 部位 | max\|x\| | 所在 | FP16 |
|---|---|---|---|
| TE (Qwen3) 層出力 | 7,014 | `te_pos/te/layer25`。**token0 の値**。token0 以外の max は TE 層全体で 442.9 (`te_pos/te/layer27`・mlp_down_in を含めると 461 = `layer27_mlp_down_in`) | 可 (余裕 9.3 倍) |
| TE MLP down_proj 入力 | 3,665 | `te_pos/te/layer02_mlp_down_in` | 可 |
| adapter block 出力 | 63 | `adapter_*/adapter/block0` | 可 |
| VAE decode | 7.8 | `decode/vae/up_block3` | 可 |
| **DiT 残差 (block 出力)** | **272,435** | `block16_out`。**block12〜21 の出力が 65504 超** (block21 = 98,351) | **不可** |
| DiT 残差 (その他の block) | block0 = 74 / block1〜11 = 4,969〜11,646 / block22〜27 = 16,717〜45,080 | block22〜27 は余裕 4 倍未満 (meta `headroom_lt_4x`) | 境界 |
| DiT gate | 4,682 | `block15_norm2_gate` | 可 (ulp 4) |
| DiT scale / shift | 843.5 / 195.4 | `block10_norm2_scale` / `block18_norm2_shift` | 可 |
| DiT FF 出力 | 710 | `block12_ff` | 可 |
| DiT 変調後入力 (modulate) | 482 | `block23_norm2_mod` | 可 |
| DiT FF down 入力 | 231 | `block12_ff_down_in` | 可 |
| DiT attn1 出力 | 231 | `block22_attn1` | 可 |
| DiT q / k (qk-norm 後) | 49.5 | `block25_attn1_{q,k}_normed` | 可 |
| DiT attn2 出力 | 14 | `block21_attn2` | 可 |
| DiT temb / norm_out / proj_out | 82 / 32 / 5.3 | `dit/temb` 他 | 可 |

- 非有限値なし (全 3153 エントリで `nonfinite` 偽)。
- 残差の外れ値は少数要素に集中している: 例 `step0_cond/dit/block16_out` は max 251,564 に対し p99.9 = 2,204・rms 422。
- **未測定** (A0' で埋める計画): to_q/k/v (norm 前)・P·V 出力 (to_out 前)・FF pre-GELU (8192 幅)・adaLN LoRA 中間 (256)・
  adapter 内 q/k/v と pre-GELU・block 別 attention logit max。
  → **A0' (`--extra-hooks`・2026-10-27) で測定済**。下表 (`docs/logs/anima-a2/a0p/meta_golden_a2.json` の `activations` / `attn_logit`)。
  条件は A0 と同じ FP32 run (既存 166 tensor は A0 golden と BIT-EXACT)。DiT は全 30 step の running max (`allsteps/*`)・
  adapter は pos / neg encode の大きいほう (`adapter_{pos,neg}/*`)・logit は `(q·k^T)*scale` (スクリプト docstring)。

  | 部位 (A0' 追加) | max\|x\| | 所在 | FP16 |
  |---|---|---|---|
  | DiT to_q / to_k / to_v (attn1・norm 前) | 399.1 / 338.7 / 114.4 | `block27_attn1_to_q` / `block23_attn1_to_k` / `block12_attn1_to_v` | 可 |
  | DiT to_q / to_k / to_v (attn2・norm 前) | 293.9 / 3.04 / 4.81 | `block12_attn2_to_q` / `block18_attn2_to_k` / `block23_attn2_to_v` | 可 |
  | DiT P·V (to_out 前) attn1 / attn2 | 64.2 / 0.77 | `block27_attn1_pv` / `block27_attn2_pv` | 可 |
  | DiT FF pre-GELU (8192 幅) | 231.5 | `block12_ff_pre_gelu` (次点 block11 = 68.5) | 可 |
  | DiT adaLN-LoRA 中間 (256) norm1 / norm2 / norm3 / norm_out | 18.4 / 53.1 / 26.9 / 4.56 | `block22_norm1` / `block25_norm2` / `block26_norm3` の `_lora_mid` / `norm_out_lora_mid` | 可 |
  | DiT attention logit attn1 / attn2 | **216.7** / 8.46 | `block25_attn1_logit` (min −19.6・**次点 block23 = 31.8** で block25 だけ突出) / `block13_attn2_logit` | 可 |
  | adapter q / k / v (self) | 5.89 / 8.19 / 10.1 | `block5_self_q`(neg) / `block5_self_k`(neg) / `block1_self_v`(pos) | 可 |
  | adapter q / k / v (cross) | 8.38 / 14.5 / 9.16 | `block3_cross_q` / `block2_cross_k` / `block5_cross_v` (いずれも pos) | 可 |
  | adapter P·V self / cross | 9.65 / 6.97 | `block1_self_pv` / `block4_cross_pv` (pos) | 可 |
  | adapter MLP pre-GELU | 48.9 | `block5_mlp_pre_gelu`(neg) | 可 |
  | adapter attention logit self / cross | 14.1 / 17.0 | `block0_self_logit` / `block1_cross_logit` | 可 |

  - 追加段はすべて FP16 上限の 1/100 未満。meta `fp16_summary.headroom_lt_4x` (19 件) は既定再ダンプと同じ集合で、追加段は 1 件も入っていない。
- 結論 (A0 時点): 「全部 BF16」は不要で、**残差だけ FP32 にすれば既存 FP16 GEMM/attention を流用できる見込み**。
  ただし上の未測定段があるため「見込み」に留める (A2-2 で確定)。
  A0' で未測定段は埋まり、追加段に FP16 範囲外は無かった。ただし範囲内であることは精度十分を意味しない
  (A2-0 の重み 0 化・A2-2 parity が残る) ので、**「見込み」のまま A2-2 で確定**する。

## 4. A1 結果 — Qwen3 0.6B TE を OV へ (研究機・2026-10-22/23)

**IR** (`export_meta.json`): 静的 `[1,128]`・入力 `input_ids` / `attention_mask` とも **i64**・出力 `last_hidden_state` `[1,128,1024]` f32
(final RMSNorm 後・有効 token `[0:n]` のみ使用・右 pad・causal)・**FP16 (compress_to_fp16)・bin 1136.9MB** (FP32 版 2273.8MB も保存)。
変換グラフ自体の忠実度 (in-memory FP32 グラフ vs torch): rel ≤ 1.38e-5・cos_min 1.00000000 (`all.log`)。

### 4.1 デバイス別 (N=100・warmup 5・計測ケース real(n=41)・`bench_L128.json`)

| デバイス | compile | 中央値 | p95 | rel_max (real) | MAE (real) | cos_min (real) | token0 rel (real / full / half) |
|---|---|---|---|---|---|---|---|
| **NPU** | 22.06s | **56.2ms** | 57.1ms | **1.11e-2** | 5.28e-3 | **0.99987** | 2.59e-2 / 3.55e-2 / 3.45e-2 |
| iGPU (GPU.0) | 5.28s | 62.6ms | 64.1ms | 1.22e-2 | 1.28e-2 | 0.99986 | 2.83e-2 / 8.11e-2 / 3.41e-2 |
| CPU | 2.42s | 128.8ms | 158.8ms | 7.22e-5 | 9.58e-5 | 1.00000 | 8.4e-6 / 2.0e-5 / 1.4e-5 |

- 定義 (`scripts/dollma_convert_anima_text_encoder.py` の `compare_hidden`): rel_max = 有効 token 内の max\|誤差\| / max\|ref\|・
  token0 rel = token0 行の max\|誤差\| / token0 行の max\|ref\| (token0 を分けて見る理由: TE の**層出力**では token0 が桁違いに大きい (layer25 = 7,014 vs 他 token ≤ 443) ため。ただし比較対象の **IR 出力 (final RMSNorm 後)** では逆で、real(n=41) の token0 max\|ref\| 25.06 < 他 token 58.10)・cos_min = token 別 cosine の最小。
- CPU 行は FP16 IR を f32 推論精度で実行した値 (`all.log` の `fp16-ir/CPU-f32` と同値)。
- NPU の全ケース: rel_max 1.05e-2〜2.05e-2 (n=1 が最大)・cos_min 0.99984〜0.99996。iGPU の full(n=128) は cos_min 0.99930・token0 rel 8.11e-2 と NPU より悪い。
- ★probe7 では Qwen2-1.5B INT4 の NPU compile が失敗している (`docs/archives/investigation-log.md` probe7 節・VPUX の重複名エラー)。
  今回の Qwen3 0.6B FP16 静的形状は NPU で compile・推論とも成功した。

### 4.2 tokenizer ゲート

- Qwen3 / T5 の OV tokenizer を変換 (Qwen は `[1,128]` 右 pad・pad=151643 / T5 は可変長・eos=1 は C++ 側で付加)。
- **ゲート対象 = E-1 の 16 本 (base / aest × p1〜p4 × pos / neg) で Qwen・T5 とも全一致**。
- 情報扱い (ゲート外): tags-sym・japanese は一致 / **newline は T5 のみ不一致** / empty は判定なし
  (OV tokenizer は空文字で n=0 を返す → C++ 側で Qwen = pad 1 個・T5 = `[eos]` に置換する特殊処理が要る・`tokenizers_note`)。
- prompt 長 (`lengths.log`): 16 本の最大は qwen 42 / t5 42 → L の目安 64 (max×1.25 を 16 の倍数へ)。

### 4.3 NPU 採用の理由と精度コスト (A5 へ申し送り)

- **NPU を載せ先にする理由は速度ではなく「全 HW 協調」の研究目的** (CLIP と同じ方針)。NPU は iGPU より 6.4ms 速いだけで、
  CPU との差は 72.5ms/回。TE は 1 枚あたり cond/uncond の 2 回なので差は約 145ms/枚 (算術)。
  e2e に対する比率は **Anima の e2e 秒が未測定なので未確定** (計画の「~1.5%」は見積り)。
- **精度コスト**: NPU は rel_max 1.1%・token0 rel 2.6〜3.5%・cos_min 0.99987 (real)。CPU (FP16 IR・f32 推論) は rel_max 7.2e-5。
  NPU の誤差は CPU より 2 桁大きい。
- **A5 に置くゲート**: 「NPU TE を流した最終画像 vs FP32 TE (CPU 経路)」の **SSIM ゲート**。CPU 経路を精度基準として残す。
- **L=64 は推奨値で未測定**。ベンチは L=128 IR のみ。L=64 IR の NPU 精度・時間・L 超過時の挙動・空 prompt は **A5 で実測して確定**する。

### 4.4 C++ グルー (研究機・2026-10-30)

- **コード**: `d3dda60` (meson の tokenizer DLL 検出パス修正・独立 commit) / `0c97dc5` (グルー初版 + test_anima_te) / `c33ce9b` (計画レビュー反映)。
  `src/infer/anima_text_tokenizer.hpp` (OV tokenizer IR を読む `AnimaTextTokenizer` と純関数 `make_qwen_padded` / `qwen_tokens_from_ov` / `make_t5_tokens`)・
  `src/infer/qwen3_encoder.hpp` (`AnimaQwen3Encoder`・入力は i64 を名前指定・CPU は `INFERENCE_PRECISION_HINT=f32`・L と出力 shape は IR から読んで検証・NPU→CPU 退避は入れない)。
  範囲は prompt → TE 出力 `[n,1024]` と T5 ids まで (adapter・DiT への接続は A3/A5)。
- **実走**: 研究機 `KIK-WIN-RTX58`・HEAD `c33ce9b`・`git status --porcelain` 空・2026-10-30 (各ログ冒頭の HEAD / porcelain / date / host 行)。
  ログは `docs/logs/anima-a1/glue/` (ファイルの意味は同ディレクトリの `README.md`)。`DOLLAMA_ANIMA_GOLDEN` = A0 golden (`models/anima/golden/anima_io.safetensors`・ラッパ `wrap_s2*.ps1`)。
  `GPU_BUSY.txt` を立てたかはラッパにもログにも記載がなく、**未確認**。

**test_anima_te** (`s2_test_anima_te_v.log`・meson のテスト名は `anima_te`)。比較対象 = golden = diffusers_anima の PyTorch CUDA FP32 パイプライン出力
(A1 の Python 経路 (OV IR) との比較ではない)。token_rel = token 別の max\|誤差\| / max\|ref\|・token0 = 行 0・rest = 行 1..n-1 の最大 (`src/tests/test_anima_te.cpp` 冒頭コメント)。

| 区分 | pos (qwen n=41) | neg (qwen n=37) | 閾値 | 判定 |
|---|---|---|---|---|
| T2 token 一致 | qwen 41 / t5 40 が golden と一致 | qwen 37 / t5 42 が golden と一致 | 完全一致 + golden `t5_weights` 全 1 | PASS |
| T3 CPU (FP16 IR・f32 推論) | token0 9.17e-06 / rest 9.74e-05 / cos_min 1 (表示 6 桁) | token0 1.18e-05 / rest 9.53e-05 / cos_min 1 | token0 ≤2e-5・rest ≤2e-4・cos_min ≥0.999999 | PASS |
| T4 NPU | token0 2.585e-02 / rest 4.14e-03 / cos_min 0.999868 | token0 1.607e-02 / rest 4.07e-03 / cos_min 0.999947 | token0 ≤5e-2・rest ≤1e-2・cos_min ≥0.9997 | PASS |
| T5 encode 中央値 (参考・ゲートなし) | CPU 127.8ms / NPU 56.3ms (N=20・n=41) | — | — | — |

- T1 (純関数) は同ログで `[T1] pure functions done`・最終行 `[test_anima_te] ALL PASSED`。T2 の `t5_weights` 全 1 の検査は結果行に出ず、`check()` の通過 = ALL PASSED に含まれる (ソース l.557-570)。
- ★**CPU token0 の余裕は小さい**: 閾値 2e-5 に対し pos 9.17e-6 (約 2.2 倍)・**neg 1.18e-5 (約 1.7 倍)** (算術)。neg (n=37) は A1 で未測だった側。閾値を緩めない方針は `c33ce9b` 本文のとおり。
- ★**閾値の射程**: T3/T4 の閾値は A1 の real(n=41) **1 ケース**の実測を基に決めたもの (`c33ce9b` 本文)。合格と言えるのは golden の 2 prompt (pos n=41 / neg n=37) だけで、
  他の長さ・prompt での合格は意味しない。A1 の `export_meta.json` `verify_fp16_ir_cpu_f32` (FP16 IR・CPU f32 推論 vs torch) では、
  full(n=128) が token0 2.048e-5 (> 2e-5)・rest 1.014e-3 (> 2e-4)、half(n=64) が rest 2.12e-4 (> 2e-4)、n=1 が token0 1.62e-5 (余裕約 1.2 倍) と、
  この CPU 閾値を超える / 余裕の小さいケースがすでにある。ただし比較相手は torch の TE 出力で A0 golden そのものではないため、「C++ でも同じケースで超える」とは断定しない (未測定)。
- T5 の秒は N=20 で、§4.1 の N=100 の中央値とは条件が違う。A1 値と並べて差を論じない。
- **異常系**: `DOLLAMA_ANIMA_GOLDEN` に存在しないパスを渡すと `FAIL: cannot load golden` → exit 1 (`s2_test_anima_te_missing_golden.log`)。

**meson test 全件** (`s2_meson_test.log`・`DOLLAMA_ANIMA_GOLDEN` 設定下): **63/63 OK・Fail 0** (meson 判定の SKIP / TIMEOUT 行なし)。
- reconfigure で `TOKENIZERS_DLL=…/openvino_tokenizers/lib/openvino_tokenizers.dll` が解決 (`s2_reconfigure.log`)。
- ★**text_conditioner と txt2img が今回初めて中身まで走った**: A2-1 (§5.1) では両者とも `[SKIP] アセットが見つかりません (tokenizers.dll): ` (パスが空) で exit 0 だった
  (`docs/logs/anima-a2/a2-1/testlog.txt` l.12・l.1566)。今回の単独 `-v` 実行で text_conditioner は token ids 4 本 完全一致 (N=77)・hidden / text_embeds / time_ids 全 PASS
  (`s2_test_text_conditioner_v.log`・CLIP-L / bigG = NPU)、txt2img は 20step txt2img で PNG 1024x1024・画素分散 > 0 の 3 項目 PASS (`s2_test_txt2img_v.log`)。
  全件走行の所要も text_conditioner 78.36s / txt2img 42.44s で、A2-1 の 0.85s / 0.20s (SKIP) と違う。
- **原因 = meson の検出スクリプトのパスずれ**: `bdf1ae1` (2026-06-25) で `scripts/dollma_find_ov_tokenizers_dll.py` が `scripts/archives/` へ移されたのに `src/meson.build` が旧パスを呼び続け、
  `ov_tok_dll` が常に空 → `-DTOKENIZERS_DLL=""` (両 test は env ではなくこの -D マクロを読む・`src/tests/test_txt2img.cpp` l.202 / `test_text_conditioner.cpp` l.146)。`d3dda60` で修正。
  §5.1・§5.2・§5.3 に残る「`tokenizers.dll` SKIP 2 本」は当時の事実の記録なので書き換えない (原因はこの節)。
- ★**影響範囲 (推論・未確認)**: パスずれの期間 (`bdf1ae1` 2026-06-25 〜 `d3dda60` 2026-10-30) に構成した build では、`-DTOKENIZERS_DLL` が機械によらず空になる
  (ソースからの推論)。この間の text_conditioner / txt2img は**どの機械でも内部 `[SKIP]` (exit 0 = meson では OK)** だった可能性が高い。
  したがってこの期間の「meson 全緑」の主張 (例: CLAUDE.md 計測表 G-8k の「S6: 53/53 緑」・`docs/measurements-log.md` の G-8k S6 (T2) 行) も、
  この 2 本は中身が走っていなかった可能性がある。当時の testlog が残っていないものは確認できない (未確認・build ディレクトリを再構成せずに使い続けた場合は旧値が残りうる)。
- 注意: OK の test が内部で `[SKIP]` を出して exit 0 する規約は変わっておらず、全件ログ (`--print-errorlogs`・OK の stdout なし) からは他の 60 本の内部 SKIP の有無は分からない。
- 付記: txt2img を `-v` 単独で流した 1 回目は **meson 自体**が出力の cp932 変換で `UnicodeEncodeError` (U+2014) を起こして落ちた (test の失敗ではない・`s2_test_txt2img_v_cp932_crash.log` は `Ok: 0 / Fail: 0`・exit 2)。
  `PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8` で再実行して OK (`wrap_s2c.ps1`)。全件走行 (`-v` なし) では起きていない。

**S2a: tokenizer の突合と空 prompt の小 golden** (`s2a_tokenize_probe.log`・スクリプト `dollma_s2a_tokenize_probe.py` は同ディレクトリに置いた写しで repo の `scripts/` には無い)。
- 版: `models/anima/.venv` (python 3.14.6) と PATH の py 3.14 のどちらも openvino 2026.2.0 / openvino_tokenizers 2026.2.0.0。
- diffusers_anima の `tokenize_with_weights` は試した 5 入力 (`(masterpiece:1.2)`・`a (b) c`・`\(x\)`・`""`・`a  b\nc`) のすべてで weights が 1.0 のみで、括弧・`:1.2`・バックスラッシュも
  そのまま token になった (重み付け記法として解釈していない)。→ 計画レビューの「括弧の解釈があれば C++ は A5 まで該当 prompt を拒否」は**前提が不成立**で、拒否は入れていない
  (5 入力・`models/anima/.venv` に入っている diffusers_anima の範囲での結論。diffusers_anima の版はどのログにも記録が無く (A0 meta の `env` は diffusers 0.38.0 まで)、A0 golden 作成時と同じ環境かも未確認)。
- Qwen: 空以外の 4 入力で OV と id 列が一致。空は Python `[151643]` (pad) に対し OV は n=0 (shape `(1,128)`・全 pad) で、C++ は n=0 を pad 1 個 (mask=1) へ置換する (`make_qwen_padded`)。
- T5: 4 入力で一致 (OV 出力 + eos と比較)。**改行入りの `a  b\nc` だけ不一致** (改行位置が Python 3 / OV 2)。空は OV shape `(1,0)` で、eos を足すと Python `[1]` と一致。
- 空 prompt の小 golden: `empty_te_hidden_f32.npy` (`prepare_condition_inputs("")`・CUDA FP32・`[1,1,1024]`・absmax 46.05・finite) と `empty_ids.json`
  (`qwen_ids` はスクリプト内の定数 `[151643]` を書いたもの・`t5_ids` は `prepare_condition_inputs` の出力 `[[1]]`)。**正典ではなく、C++ test は使っていない**。

**残件 (A1 の ✅ に含めない・A5 で決める)**
- T5 の改行の扱い (正規化するか拒否するか)。★承認計画 (計画レビュー反映節) では **S2a で決める**予定だったが、S2a では決めずに A5 へ送った。
  送る判断をしたのはメインセッション (2026-10-30・依頼者申告) で、**ユーザー未決裁**。現状の C++ は改行入り prompt を拒否も正規化もしない (`tokenize_t5` は OV の T5 出力に eos を足すだけ・`src/infer/anima_text_tokenizer.hpp`)。
- Qwen の n==L (=128) の prompt は C++ が `length_error` で拒否している (IR が L で切り詰めるため区別できない)。拒否のままでよいか・退避先を持つか。
- L=64 IR の精度・時間 (§4.3)。
- NPU→CPU 退避 (グルーには入れず、backend 構築側の責務とした)。
- 空 prompt: C++ の置換経路 (OV n=0 → pad 1 個 → TE) を Python の hidden と突き合わせていない。上の小 golden を C++ test に入れるかは未決。
- A5 の SSIM ゲート (NPU TE の最終画像 vs CPU 経路・§4.3) は従来どおり A5。

**A1 を ✅ にした根拠**: 計画 (repo 外・`sequential-exploring-haven.md`「A0/A1 完了・参照用」節) の A1 の中身は「OV 変換 + 3 デバイスのベンチ + tokenizer 変換 + C++ グルー
`qwen3_encoder.hpp` + test_anima_te」で、検証は「OV IR vs torch の誤差 + 中央値時間 (N=100)・test_anima_te 緑 (`meson test -C build anima_te`)」。この全部が揃った。
§4.3 の「A5 で実測して確定」する項目 (L=64・L 超過時の挙動・空 prompt) は同計画の「A1 申し送り (A5 で回収)」節で A5 の担当とされており、A1 の完了条件ではない。

## 5. A2 方式 — **推奨・A2-2 で確定**

> 計画本文 (2026-10-23 承認・Fable 独立レビュー「修正して承認」の修正 8 点を反映済) からの転記。方式は**推奨**であり、
> A2-2 の 4 block parity で確定する。BF16 全面化など方式変更が要る場合は再提示。

- **残差 x は FP32** (4096 token × 2048 × 4B = 32MB/バッファ・B=2 で 64MB)。
- **timestep / 変調経路は全部 FP32**: time_proj → t_embedder → AdaLN-LoRA → shift/scale/gate (と norm_out 変調) を FP32 `[B,C]` で持つ。
  理由: timestep には σ がそのまま入り (diffusers_anima の `ANIMA_SAMPLING_MULTIPLIER = 1.0`)、σ の最小は 0.0955。
  time_proj (2048 幅・half 1024) の最小周波数は 1e4^(-1023/1024) ≈ 1.0e-4 なので、sin 成分は 0.0955 × 1.0e-4 ≈ 1e-5 となり
  FP16 の正規化数の下限 (6.1e-5) を下回る = サブノーマル (算術)。
  既存 `launch_timestep_embedding` は FP16 出力 (`src/kernels/timeembed.cu` l.47-48)。gate 4,682 の FP16 ulp は 4。
  M=B の小 GEMM は純 FP32 の口を使う (既存 `launch_gemm_f32` は既定 TF32・純 FP32 は env `DOLLAMA_VAE_GEMM` 依存 = `src/kernels/gemm.cu` l.478-479 (HEAD `30a7a61`))。
- **block 内の重い演算は FP16**: `ln_modulate` (FP32 in → FP16 out) → q/k/v・FF は既存 `launch_gemm_fp16` (GemmEx・FP32 累積) と
  `launch_attention_fast` を流用。
- **枝出力 GEMM 3 本 (attn1.to_out / attn2.to_out / ff.net[2]) は FP16 in / FP32 out 案** (新規 `launch_gemm_fp16_out_f32`)。
  y の FP16 丸め × gate 4,682 の増幅を消す狙い。★**枝出力を FP16 out にするか FP32 out にするかは未確定** — A2-2 で両案を実測して決める。
  → **§5.3 で変更**: 準備段 P3 の模擬で両案を比べて推奨を出し、**最終決定はユーザー**。
  → 2026-10-30 ユーザー決裁 (メイン経由・依頼者申告) で、準備段は**推奨を出さず数値の提示のみ**に変更 (§5.3「決裁点」の注記)。P3 で両案とも全枝 PASS・比較表は §5.3「結果」R-b②。最終決定はユーザーで**未決**。
  → 2026-10-30 ユーザー決裁 (依頼者申告): 枝出力は**設定で FP16 / FP32 を切替・既定は FP32 out**・A5 で既定を見直す (§5.3「決裁点」の 2 つ目の注記)。上の「未確定」「未決」は当時の記録。
- 重み: BF16 → FP16 変換ロード。範囲外・サブノーマルの有無は A2-0 で検出する。
  精度が足りない場合の保険 (精度レバー) は 枝出力 FP32 → q·k 経路 → 該当層 BF16 GEMM の順。
  → 2026-10-30 決裁で 1 段目の枝出力 FP32 は既定側に入った (保険ではなく既定・FP16 out は設定で選ぶ側)。

### 5.1 A2 の小段

| 小段 | 内容 | 合格条件 (計画) | 結果 |
|---|---|---|---|
| A2-0 | 重みレンジ検査 `scripts/dollma_check_anima_weight_range.py` (on-disk dtype・\|w\|>65504 件数・サブノーマル件数・0 化件数・tensor 種別別 min/max)。出力 `docs/logs/anima-a2/` | pytest 緑 + 実重みの件数表 (inf・0 化 0 件が期待値・サブノーマル件数は記録) | **実施 (2026-10-27)・期待「0 化 0 件」は未充足** (この期待自体が合否基準として不適切だった・§5.2)。`anima-base-v1.0` 685 tensor 全 BF16・非有限 0・\|w\|>65504 0・cast inf 0 (inf は充足) / 実 cast で 0 になる非ゼロ **7,945** (閾値 \|w\|<2^-24 の数え方では 14,703) / サブノーマル 15,198,412 / 不正確変換 1,180,042 / 最大 \|w\| 123 (`adapter_embed`)。verdict「FP16 範囲外 / 不正確変換あり」(範囲外 = サブノーマル側・上限超えは 0 件)。pytest 20 passed (開発機)。詳細は表下「A2-0」 |
| A0' | golden 再ダンプ (`scripts/dollma_dump_anima_golden.py`): 捕捉 block {0,15,25,27} + block27 出力 (`--capture-blocks a2`)・未測定段の hook (`--extra-hooks`)・**bf16 teacher-forcing 物差し** (`--tf-bf16`・閾値の物差し)。tf-bf16 = FP32 run の step0 cond で、各捕捉 block の入力を bf16 化して当該 block の bf16 コピーに**単独で**通し `dit_b{N}_tfbf16_*` で保存 (次 block の入力は FP32 のまま = block 間で誤差が累積しない・rope cos/sin は FP32 のまま渡す)。`--dtype bf16` (full-bf16 run・誤差が累積する) は A3 e2e の物差しで **A2 判定には使わない**。`--determinism` と複数 block 捕捉の同時指定は不可 (validate_args) → 決定性は別プロセス 2 本の `--compare` で見る | ゲート全 PASS・既存 golden (block0) と bit 一致 (`--compare --common` = 共通キーのみ比較・片側のみのキーは FAIL にしない) | **充足 (2026-10-27)**。既定再ダンプ: ゲート 5 ALL PASS・同一プロセス 2 回 BIT-EXACT・既存 golden と 166/166 BIT-EXACT。a2 (`--capture-blocks a2 --extra-hooks --tf-bf16`): ゲート ALL PASS・`--common` 共通 166 キー BIT-EXACT・別プロセス a2_b と 670/670 BIT-EXACT・tf-bf16 キー 222 本 (4 block)。詳細は表下「A0'」 |
| A2-1 | 新規カーネル (`src/kernels/` に追加のみ・各 `src/tests/test_<k>.cu`): ln_modulate / gated_residual_add / rms_norm_rows / rope_apply / gemm_fp16_out_f32 / 純 FP32 GEMM の口 / FP16→FP32 変換 / plain add / embedding gather | 研究機 `meson test -C build` で新規 test 緑 + 既存 test 全緑。単体 test は相対/ulp 閾値・massive activation パターン入力必須 | **新規 6 本 全 PASS (2026-10-27)**・初回 compile 成功 (修正 commit なし・閾値は `7c9462e` のまま)。meson 61 本 = OK 60 (うち text_conditioner / txt2img は `[SKIP] tokenizers.dll` で exit 0 = 中身は未実行) / **TIMEOUT 1** (`scheduler` 30.33s・単独再実行 0.36s OK) / FAIL 0。★部品だけでは block を組めない (§5.2 重大 3)。詳細は表下「A2-1」 |
| A2-2 | 4 block 部品 parity (block {0,15,25,27})。比較量は delta (= out − in) と枝ごとの gate⊙y。attn2 など小さい段は rms 比 MAE | 閾値 = bf16 teacher-forcing (`dit_b{N}_tfbf16_*`) vs FP32 golden の乖離 (段別)。それ以下なら合格 | **未着手** (parity ハーネス未実装・A2-2 計画自体は 10-23 承認済みだが、2026-10-27 の A2 レビュー (§5.2) で物差し・部品の不足が指摘されたため (部品不足はソース確認済み・物差しの不足はレビューの算術 + 推測 + 判断)、先に準備段 A2-P (§5.3・2026-10-27 承認・実装中) を行い、その後ハーネス設計案をユーザーに提示してから着手・2026-10-27 時点 → 2026-10-30 にハーネス設計案をユーザー承認 (依頼者申告)・承認済み・着手で、A2-2 の実装は HEAD `4e24cc7` (git 管理下) には無い・作業ツリーの未 commit 変更は対象外 = §5.3「決裁点」の 2 つ目の注記)。この着手確認と、重み方式の判断 (表下「A2-0」) は別の判断。★「閾値 = tf-bf16 の out/delta」は甘いとレビューで指摘 (§5.2 重大 1・2) → 物差しは §5.3 の準備段 (P1・P3) で作り直す。→ 2026-11-06 追記: U1・H1・H2 は実施済み。H2 は 32 組すべて FAIL (R 全組・B2 5 組・B1 HOLD 2 組 (他の 30 組は PASS)・A / M は全 32 組で PASS (FAIL・HOLD 0 件))・停止規則で停止 → ゲート R・B2 を置換する決裁 (D1・D2) の後、診断段へ。**未完了** (§5.4) |
| A2-3 | 記録: 本書の新設 + CLAUDE.md 計測表 A0/A1 行 | record-auditor の検査 | 本書 (検査前) |

**実走条件 (共通)**: 研究機 `KIK-WIN-RTX58`・2026-10-27・HEAD `7c9462e`・作業ツリー clean・研究機で commit なし
(HEAD と clean は開発機セッションの ssh 確認による申告で、ログ本文に HEAD の記載は無い)。ログ一覧は `docs/logs/anima-a2/README.md`。

**R0 (コード前提の照合)**: 研究機 diffusers 0.38.0 の `transformer_cosmos.py` `CosmosTransformer3DModel.forward` は block を
`block(hidden_states, processed_encoder_hidden_states, embedded_timestep, temb, image_rotary_emb, extra_pos_emb, attention_mask, controlnet_residual)`
の全位置引数で呼ぶ → `image_rotary_emb` は index 4 = スクリプトの `TF_ROPE_ARG_IDX = 4` と一致 (`--tf-bf16` が rope cos/sin を
FP32 のまま渡す前提)。照合の記録は `docs/logs/anima-a2/r0.log` (開発機セッションの転記・生出力ではない)。

**A2-0** (`a2-0/anima_weight_range_summary.txt`・`.json`):
- 定義 (`scripts/dollma_check_anima_weight_range.py` 冒頭 docstring): サブノーマル = 0<\|w\|<2^-14・0 化 (閾値) = 0<\|w\|<2^-24・
  cast 0 = 実際に `half` へ cast して 0 になった非ゼロ (RNE なので 2^-25 以下)・不正確 = half→float で元値と不一致。
  BF16 の仮数は FP16 より短いので、FP16 正規範囲内の BF16 値は正確に変換される (算術)。よって不正確 1,180,042 件はサブノーマル域で起きている。
- 要注意 tensor (inf / 0 化 / サブノーマル / 非有限のいずれかを持つ) は 557 / 685。0 化 (閾値) の比率が最も高い種別は
  `qk_norm_weight` (429 / 14,336 要素・nz_min 2.514e-30)。重み要素全体に対する cast 0 は 7,945 / 2,091,068,928 (算術で 3.8e-6)。
- **方式判断はユーザー判断事項**: BF16 → FP16 変換ロード (§5) を続けるか、精度レバー (§5 末尾の順) へ進むかは、
  §5.3 の準備段 P4 (重み往復 ablation) と A2-2 parity の結果を見て決める。期待「0 化 0 件」は満たしていない (期待自体の不適切さは §5.2)。
  この判断は A2-2 の着手確認 (§2) とは別。
  ★A2-2 の比較量 (自作 FP16 経路の総誤差 vs tf-bf16 物差し) 単独では、**重み 0 化・サブノーマルの寄与は分離できない**
  (分離には FP32 重み vs FP16 変換重みの ablation 等が要る)。
- pytest: 研究機に pytest が無いため、開発機で `py -3.12 -m pytest scripts/tests/test_dollma_check_anima_weight_range.py -q` = 20 passed
  (純関数のみ・実重みは通らない。record-writer が 2026-10-27 に開発機で再実行して確認)。`--selftest` ALL PASS は研究機での実行が依頼者申告
  (ログ未回収)・開発機の再実行でも ALL PASS。
- **`anima-aesthetic-v1.1` は未検査**。

**A0'** (`a0p/`・ハーネス `gpu_r3.ps1` = 再ダンプ → 比較 → a2 → a2_b → 比較 2 本を順に実行・GPU_BUSY.txt を作成/削除):
- 決定性: a2 / a2_b の `anima_io.safetensors` の**ファイル** sha256 は異なる (`2fce5746…` / `06ef6dfe…`・各 log 末尾) が、
  tensor 比較は 670/670 BIT-EXACT (`cmp_a2_vs_a2b.log`)。既定再ダンプも A0 golden と tensor 166/166 BIT-EXACT だが、ファイル sha256 は
  `182ada5f…` vs `a8ba837b…` で異なる (サイズは両方 613,791,410 byte・各 meta `io_safetensors_bytes`)。
  → **golden の同定はファイル sha256 ではなく tensor 比較で行う**。ファイル差の原因はログに無い (safetensors metadata の順序と**推測**・§3.2 の A0 の注と同じ扱い)。
- pytest (A0' 追加関数・`scripts/tests/test_dollma_dump_anima_golden_a0p.py`): 研究機では未実行。開発機で
  `py -3.12 -m pytest scripts/tests -q -k anima` = 92 passed (うち a0p / weight_range の新規 47) は `7c9462e` の commit 本文の記載で、
  record-writer が 2026-10-27 に開発機で再実行し同数 (92 passed・新規 2 ファイル単独で 47 passed・a0p 単独で 27 passed) を確認。
- tf-bf16 キー 222 本 = block 0 / 25 / 27 が各 56・block 15 が 54 (b15 の `in_hidden` / `out` は FP16 超過で f16 複製を省略 = meta `f16_skipped`)。
- 健全性 (研究機で `a0p/health.py`・step0 cond の block 出力 `dit_b{N}_out_f32` vs `dit_b{N}_tfbf16_out_f32`・`health.log`):

  | block | rel_l2 | cos | max\|ref\| (FP32 出力) | NaN |
  |---|---|---|---|---|
  | 0 | 1.32e-2 | 0.999913 | 32.8 | なし |
  | 15 | 2.86e-3 | 0.9999972 | 251,503 | なし |
  | 25 | 4.81e-3 | 0.9999925 | 14,477 | なし |
  | 27 | 3.75e-3 | 0.9999932 | 40,084 | なし |

  block 出力は残差が支配する量 (§7) なので、これは A2-2 の比較量 (delta・gate⊙y) ではなく物差しが壊れていないかの確認に留まる。
  **b0 だけ rel_l2 が他より大きい理由**: レビュー (§5.2 重大 1) の説明は「残差が小さく、枝の誤差が露出する唯一の block だから」で、**推測** (再計算で確認可・未実施)。→ 2026-10-30 追記: R-a (P1) の数値で検討した結果は §5.3「結果」の「b0 仮説」(「残差が小さく delta の誤差が out に露出」までは整合・「枝の誤差」と「唯一」は不支持)。
  b0 の出力 max\|ref\| (32.8) が他 block (最小 14,477) より 2 桁以上小さいことはログで確認済み。逆に b15/b25/b27 の値は bf16 残差丸めに支配されている見込み (§5.2)。
  → **この表 (block 出力の rel_l2) を A2-2 の閾値に使わない**。物差しは §5.3 の準備段 P1 で枝ごとに作り直す。
- GPU used peak (nvidia-smi 3 秒ポーリング・GPU 全体の used で他プロセス分を含む・`gpu.status`): 再ダンプ 11641 / a2 12335 / a2_b 11549 MiB。
  A0 と同じく FP32・hook 付きの値で、自作実装の見積りの分母にしない。
- RAM: `gpu.status` の `peakRAM_MB=4` は**無効** (計測対象が実際の Python プロセスでない。venv の `python.exe` ランチャを測ったためと推測)。
  別ポーリング `poll.txt` (採取スクリプトは未回収・開始時刻の記載なし) では python WorkingSet 最大 19,340MB・空き物理メモリ最小 2,117MB。
- 所要: 再ダンプ 429s (決定性の 2 回目を含む)・a2 270s・a2_b 488s。a2_b の差はほぼロード (a2_b 227.2s vs a2 10.8s・step 時間は同じ約 2.2s/step・
  各 log 先頭行と meta `timing_sec`)。ロードが遅かった原因は**未検証** (候補: 並行作業 / 直前に書き出した io 8.8GB (a2 の 8787.9MB) と python WorkingSet 最大 19GB による
  ページキャッシュ追い出し 等)。

**A2-1** (`a2-1/`):
- `compile1.log`: ビルドは error なしで完走 (ログ末尾の ninja 表示は `[255/256]` の link まで・`FAILED:` 行なし・続く `test1.log` 冒頭が `ninja: no work to do.`)。warning は D9025 (`/std:c++14` 優先・657 行) と
  #177-D (未参照の `WM_MAX_DH` / `launch_conv2d_f32` = `1d15e79` / `01b0789` 由来の既存シンボル) 等。
- `test1.log` (meson 並列実行): 61 本中 OK 60 / TIMEOUT 1 (`scheduler` 30.33s) / FAIL 0。`test_scheduler_rerun.log`: 単独で 0.36s OK。
  timeout が並列負荷によるものかは**未検証**。「既存 test 全緑」は単独再実行で補った形。
- ベンチ (cudaEvent 中央値・**warmup 3 / N=20** = `src/tests/dit_test_util.cuh` の `bench_median_ms`。`docs/testing.md` の CUDA ベンチ規約
  warmup 5 / iters 50〜100 より軽い)。exe 単体の実行 (`run_*.log`・他の GPU 負荷の有無は記録なし) と meson 並列実行 (`testlog.txt`) の値:

  | ベンチ | exe 単体 (`run_*.log`) | meson 並列 (`testlog.txt`) |
  |---|---|---|
  | ln_modulate B2 T4096 C2048 | 0.128288 ms / 784.7 GB/s | 0.129184 ms / 779.2 GB/s |
  | gated_residual_add f16-y B2 T4096 C2048 | 0.20384 ms / 823.1 GB/s | 0.20688 ms / 811.0 GB/s |
  | rms_norm_rows qk-norm B2 S4096 H16 Dh128 (C=128) | 0.047776 ms / **1404.66 GB/s** | 0.069376 ms / 967.3 GB/s |
  | rms_norm_rows qk-norm B2 S512 H16 Dh64 (C=64) | 0.011616 ms / 361.1 GB/s | 0.006496 ms / 645.7 GB/s |
  | rms_norm_rows pre-norm B2 T512 C1024 | 0.011872 ms / 353.3 GB/s | 0.013344 ms / 314.3 GB/s |
  | rms_norm_rows width2048 B2 T4096 | 0.069952 ms / 959.4 GB/s | 0.065632 ms / **1022.5 GB/s** |
  | rope_apply B2 H16 S4096 Dh128 | 0.07872 ms / 852.5 GB/s | 0.078976 ms / 849.7 GB/s |
  | split_heads / merge_heads B2 T4096 H16 Dh128 | 0.148864 / 0.1488 ms (450.8 / 451 GB/s) | 0.153856 / 0.155584 ms (436.2 / 431.3 GB/s) |
  | f16_to_f32 n=16,777,216 | 0.127808 ms / 787.6 GB/s | 0.130368 ms / 772.1 GB/s |
  | gemm fp16→f32 M8192 N2048 K2048 | 0.6176 ms / 111,269 GFLOPS | 1.01363 ms / 67,795 GFLOPS |
  | gemm f32_pure M2 N6144 K256 | 0.013056 ms / 481.9 GFLOPS | 0.01376 ms / 457.2 GFLOPS |

  - **これらは性能値として扱わない**。① 同じ設定で exe 単体と meson 並列の差が大きい (rms qk-norm 1404.66 vs 967.3 GB/s・gemm 111,269 vs 67,795 GFLOPS)。
    ② GB/s が RTX5080 の DRAM 帯域 (公称約 960 GB/s・repo 内に実測なし) を超える値がある (1404.66・1022.5)。
    rms qk-norm の読み書きは 32MB + 32MB = 64MB (`src/tests/test_rms_norm_rows.cu` の `bytes` 計算・out-of-place) で、
    L2 キャッシュ (公称 64MB) に載っている可能性がある (**推測・未検証**)。ただし反例がある: width2048 (8192×2048) も要素数 16,777,216・
    読み書き 64MiB で qk-norm (131072×128) と同じなのに、exe 単体で 1404.66 vs 959.4 GB/s に分かれる → **L2 常駐だけでは説明できない (原因未特定)**。
    **DRAM 帯域の値として引かない**。

### 5.2 A2 レビュー (2026-10-27) と A2-2 前の準備段

> 2026-10-27 の作業 (A2-0 / A0' / A2-1 の実装と実走) に対する独立レビュー (Opus・読み取りのみ) の要点。レビュー原文は repo 外で、
> 本節は依頼者経由の要約からの転記。区別: **確認** = ログ・ソースで確かめた (確かめた者を書く) / **推測** / **算術** = 算術見積り (実測ではない)。

**確認済み事項**
- 実走証拠はログどおり (レビュー確認)。
- meson の「OK 60」には text_conditioner / txt2img の `[SKIP] アセットが見つかりません (tokenizers.dll)` (exit 0) が含まれる
  (`a2-1/testlog.txt` l.12・l.1566・record-writer 確認)。
- golden のファイル sha256 は tensor bit 一致でも異なる (A0 `a8ba837b…` vs 再ダンプ `182ada5f…`・同サイズ 613,791,410 byte・record-writer 確認)。
  同定は tensor 比較で行う。原因は safetensors metadata の順序と**推測**。
- 開発機 `py -3.12 -m pytest scripts/tests/test_dollma_dump_anima_golden_a0p.py` = 27 passed (レビュー・record-writer 再実行で確認)。

**重大 1 (レビューの見立て) — tf-bf16 の block 出力 / delta の差は bf16 の残差丸めに支配されている**
- 測ってあるのは block 出力 (`out`) の差だけで、**delta (out − in) は `health.py` で測っていない** (`a0p/health.py` は `dit_b{N}_out_f32` と `_tfbf16_out_f32` のみ比較・record-writer 確認)。
- **算術** (値は `a0p/health.log` で確認): b15 の max_abs 1043 ≈ \|x\|~2.5e5 での bf16 ulp 1024 (2^17〜2^18 の範囲・仮数 7bit)・
  b27 の 393 ≈ ulp 256 の約 1.5 倍。rel_l2 2.9〜4.8e-3 は「bf16 丸め 4 回」の下限見積り ~2.3e-3 と同程度 (レビューの算術見積り)。
- 残差加算が bf16 で行われているのは**推測**。計画 (§5) は FP32 残差なので、out / delta を閾値にすると**甘い**。
- tf-bf16 は block 入力の浮動小数 tensor をすべて bf16 化しており、embedded_timestep / temb も bf16 になる (rope だけ FP32)
  (`scripts/dollma_dump_anima_golden.py` `register_tf_bf16` の `cast_floats`・record-writer 確認) → gate の丸めが物差しに入る。
- b0 が悪く見えるのは、残差が小さく枝の誤差が露出する唯一の block だから (**推測**・再計算で確認可)。→ 2026-10-30 追記: R-a (P1) の数値で検討した結果は §5.3「結果」の「b0 仮説」(「残差が小さく delta の誤差が out に露出」までは整合・「枝の誤差」と「唯一」は不支持)。
- 対策 (再走不要): golden_a2 にある tfbf16 キー (`norm{1,2,3}_gate`・`attn1_out`・`attn2_out`・`ff_out`・キーの存在は meta `saved_keys` で確認) から
  FP32 で Σ gate⊙y を組み、枝ごとの rel_l2 を出して閾値を作り直す (レビューの対策案 → §5.3 の P1 で行う)。

**重大 2 — tf-bf16 は許容上限であってバグ検出器ではない**
- FP16 は bf16 より仮数が 3bit 多い (算術) → bf16 並みの誤差なら通る物差しでは、FP16 経路のバグが閾値内に隠れ得る。
- 第 2 の物差し = **計画方式 (FP16 重み・活性 / FP32 残差・変調) の PyTorch 模擬 (teacher-forced)** を正しさのゲートにする (レビューの対策案 → §5.3 の P3 で行う)。
  枝出力を FP16 にするか FP32 にするか (§5 で未確定) は、P3 で推奨を出し、最終決定はユーザー。
  → 2026-10-30 ユーザー決裁 (依頼者申告) で「推奨を出し」は「数値の提示のみ」に変更 (§5.3「決裁点」の注記)。最終決定はユーザーで未決。
  → 2026-10-30 ユーザー決裁 (依頼者申告) で決定済み: 設定で切替・既定 FP32 out。あわせて step0 uncond を A2-2 の標本に含めると決まった (下の「標本は step0 cond…」への対応・§5.3「決裁点」の 2 つ目の注記)。
- 標本は step0 cond・B=1・1 prompt のみ。attn1 logit 216.7 (block25・§3.4) は全 step の running max で、どの step かは未特定。
  → 2026-10-30 P6 で **step0 uncond** と特定 (§5.3「結果」P6)。標本 (step0 cond) はこの入力を含まない。
- 指標 (rel_l2 / max / token 別) が未定義 → massive activation の token とそれ以外を分けて定義する。

**重大 3 — A2-1 の部品だけでは block を組めない** (レビュー指摘。record-writer が確かめた箇所は付記)
- attention: Dh=128・Sk=512・大 logit が未テスト (`src/tests/test_attention_fast.cu` の正確性ケースは Dh 64 / 80 / 40・record-writer 確認)。
- `ln_modulate` / `gated_residual_add` は shift / scale / gate を `b*C` の stride で読む (`ln_modulate.cu` l.51-52・`gated_residual_add.cu` l.28・record-writer 確認)。
  AdaLN の出力 `[B, 3C]` を chunk のまま渡すと B≥2 (CFG) で誤る。B=1 の golden では検出できない。
- FP32 SiLU が無い (既存 `launch_silu` は FP16)・BF16 ローダと重み名の対応表が無い (`DeviceWeights` は F16 以外で throw・§7)・
  rope 表の生成 (NTK θ・§6) が未実装。

**中・軽微**
- 中: `launch_embedding_gather_f16` は T5 weights の乗算と 512 長 zero pad を**入力側**で行う (`src/kernels/dit_misc.cuh` のコメント) が、
  §6 では adapter **出力側**。A3 で効く話で、研究機の diffusers で要確認。
- 中: ln_modulate テストの scale は N(0, 0.5) だが、実モデルの norm2_scale 最大は 843.5・shift 最大は 195 (§3.4)。
- 軽微: `gemm_f32_pure` は handle の `CUBLAS_DEFAULT_MATH` に依存する (`src/kernels/gemm.cu` l.373 の設定は record-writer 確認・PEDANTIC 推奨はレビュー)。
  小カーネルのベンチはクロック状態に依存する。

**A2-0 の意味の読み直し** (種別集計は `a2-0/anima_weight_range.json` の `by_category` / `tensors` で record-writer 確認)
- **計画 (§5) どおりの内訳**: cast 0 の 7,945 件のうち、計画で FP32 の変調経路に載る重み = adaLN_linear_1 / adaLN_linear_2 / time_embed_linear /
  final_layer の adaLN (`adaln_modulation.{1,2}`) = 882 / 680 / 271 / 14 の計 **1,847 件** → BF16→FP32 は無損失 (算術) なので消える。
  FP16 に残るのは **6,098 件** = FP16 GEMM 行き 5,699 (dit_linear_attn 2,736・dit_linear_mlp 2,832・adapter_linear 124・final_layer.linear 7) +
  qk_norm_weight 399。qk-norm 重みは A2-1 のテストでも FP16 重みで検証している (`src/tests/test_rms_norm_rows.cu` l.172-173 の DiT / adapter qk = `WMode::Half`・record-writer 確認)。
- **レビューの設計案**: qk-norm 重みも `_wf32` (`launch_rms_norm_rows_f16_wf32`) で FP32 のまま持てば、FP32 経路 2,246 / FP16 に残る 5,699 になる。計画の変更案であり未決。
- FP16 に残る分は \|w\| ≤ 2^-25 なので影響は小さい見込み (**算術上界**・実測ではない)。§5.3 の P4 で「全重み往復 / FP16 GEMM 行きの重みだけ往復」の 2 通りを実測して確かめる。
- → 「0 化 0 件」の期待は**合否基準として不適切**だった (未充足の記録はそのまま残す)。重み変換の誤差は、重みだけ bf16→fp16→fp32 と往復させた
  FP32 block と元の block の比較で単独に切り出す (§5.3 の P4)。

**次の段 (ユーザー指示 2026-10-27「その順で進めて」・依頼者申告)**: ① 記録の commit → ② A2-2 前の準備段の計画 → ③ A2-2 ハーネス設計。
- 準備段の中身 (案): 物差しの作り直し (再走不要) / 計画方式の PyTorch 模擬 / 重み往復 ablation /
  不足部品とテスト (attention Dh128・Sk512・大 logit・変調の stride・FP32 SiLU・BF16 ローダ + 名前表・rope 表生成と golden 突合) /
  logit 216.7 の step 特定。
- 準備段の計画は **2026-10-27 ユーザー承認** (依頼者申告・承認の一次記録は repo 外)。転記は §5.3。

### 5.3 A2-P 準備段 (2026-10-27 承認)

> 転記元: 開発機の plan ファイル `~/.claude/plans/misty-enchanting-hejlsberg.md` (**版管理外**・本節に転記した範囲が正本)。
> 承認 = 2026-10-27 ユーザー (依頼者申告・承認の一次記録は repo 外)。K4 も計画承認で了承済み。状態: **実装中** (結果は R-a = P1・P2 の研究機実走・R-b の途中確認 R-b0 (K1〜K4・K6 のビルド + meson test)・K6 golden 突合の別走・レビュー是正後の再実走 R-b0b の分のみ・本節末尾「結果」)。
> → 2026-10-30 更新: 状態 = **作業は完了** (順序 ①〜⑤ を実施し、P1〜P5・K1〜K6 の合格条件を満たした・P6 は step を特定・⑥ = 本記録。任意の K7 は未実施)。
> 未決の決裁 (ユーザー) は 2 件: **枝出力 FP16 / FP32 の決定**・**P6 で特定した step0 uncond を A2-2 の標本に含めるか** (「結果」P6)。準備段では推奨を出さず数値の提示までとする (ユーザー決裁 2026-10-30・下の「決裁点」の注記)。完了と判断した根拠は「結果」末尾の「A2-P の完了判断」。
> → 2026-10-30 更新 (2 つ目): 上の未決 2 件はどちらもユーザー決裁で決まった (依頼者申告・「決裁点」の 2 つ目の注記)。A2-P に残る未決の決裁は無い。

**目的**: §5.2 の指摘 3 点 (物差しが甘い・バグ検出器が無い・部品不足) に対し、「物差し 2 層 + 不足部品 + A2-2 用の軽量 golden」を揃え、
成果物をそのまま A2-2 ハーネスで使う。A2-2 ハーネス本体の設計 (この後別に提示) と A3 以降は範囲外。

**方針**: 実装・pytest・純 C++ test・commit は開発機。研究機は git bundle で同期して実走のみ (commit しない・作業ツリー clean・成果物は
`E:\Develop\dollama-runs\anima-a2\prep\` → `docs/logs/anima-a2/prep/`)。物差しと模擬は研究機の **CPU torch** で作る。GPU 実走は GPU_BUSY.txt で排他。CPU の重い実走も golden ダンプ等と時間をずらす。
研究機実走の報告には HEAD 一致と `git status --porcelain` が空であることを含め、ログにも書く (計画の「検証」節)。
CUDA 部品は既存の口を壊さず新しい口を足す (例外は K4)。各段は Fable レビュー → 次段。記録は record-writer → record-auditor。

**物差し・模擬 (Python)**

| 小段 | 内容 | 合格 | 止める |
|---|---|---|---|
| P1 物差し作り直し `dollma_anima_a2_ruler.py` | golden_a2 のみ読む (重み不要)。使用キーの tensor 内容 sha256 manifest。FP32 キーで `out − in` ≡ `Σ g_k⊙y_k` の整合 (tfbf16 側の不一致 = 残差丸め量)。枝 (attn1/attn2/ff) ごとに y・g⊙y (tfbf16 gate / FP32 gate の 2 通り)・Σ・delta の rel_l2・cos・max・token 別 p99/max。massive / 非 massive 分離 (FP32 in_hidden の行 max > 32×median・**定数は P1 で凍結**)。b0 仮説の検証・block25 step0 cond の attn1 logit をオフライン計算 | FP32 側整合 rel_l2 ≤ 1e-6・4 block × 3 枝の表 | FP32 側 > 1e-4 (キー解釈の誤り) |
| P2 名前対応表 `dollma_anima_name_map.py` | Cosmos 名 → diffusers 名を規則で書き換え、bf16 ビット完全一致で検証。685 tensor 全件。JSON を commit | 全件一致 | 名前変換以外 (reshape・分割等) が 1 件でもある |
| P3 計画方式の模擬 `dollma_anima_block_sim.py` (P2 依存) | diffusers forward を使わず §6 どおりに書く (C++ 演算順の仕様書を兼ねる)。モード `fp32` / `fp32_wrt` (= P4) / `scheme_f16out` / `scheme_f32out` / 参考 `bf16_fr`。scheme = FP16 重み・活性 (qk-norm 重みも FP16 = §5 計画と A2-1 テストどおり・計画に明記が無かった点を開発機セッションが 2026-10-27 に確定)・FP32 残差・FP32 変調・LN 2 パス FP32・GEMM は FP16 入力 + FP32 演算・P は FP16 丸め・GELU erf FP32。入力は chained / branch-isolated の 2 通り | ① `fp32` vs golden の全中間量 rel_l2 ≤ 1e-5 ② scheme 2 案の枝誤差 ≤ P1 物差し (FP32 gate 版)。→ 2026-10-30 ユーザー決裁 (メイン経由・依頼者申告。`c547487` 本文にも同記載): ② に **massive 群の判定**を加える (massive token のある block = b15 で群 all に加えて massive 群も物差し以下) | ① > 1e-3 = 構造不一致 → §6 見直し / ② を両案とも満たさない枝 → 方式変更をユーザーへ。**状態 (2026-10-30)**: `c547487` で実装・研究機 R-b② で **PASS** (「結果」R-b②) |
| P4 重み変換の寄与 | P3 `fp32_wrt` で往復集合 3 通り: ① 全重み ② FP16 に載る重み全部 (GEMM 行き + qk-norm = §5 計画の 6,098 側) ③ GEMM 行きのみ (= `_wf32` 案の 5,699 側・参考)。§5.2 の「FP32 経路で消える分」の見積りを実測で確認。注: 計画原文 (plan ファイル l.33) は「全重み往復 / FP16 GEMM 行きの重みだけ往復の 2 通り。§5.2 の『2,246 件は FP32 経路で消える』を実測で確認」で、§5.2 の内訳是正 (1,847 / 6,098) より前に書かれたもの。開発機セッションの判断 (2026-10-27・依頼者申告) で P3 scheme の qk-norm 重みを FP16 と確定したのに合わせ、往復集合を 3 通りにした (`_wf32` 案は未決のまま) | (表を出す) | 重み往復だけの誤差 ≥ scheme 誤差の半分 → 重み方式をユーザーへ。止める条件の読み方 = **集合 ② (f16path) で、どちらかの scheme に対する比が ≥ 0.5 なら STOP** (開発機側の解釈・`c547487` 本文に「レビューで妥当と評価」・ユーザー決裁ではない)。**状態 (2026-10-30)**: R-b② で **PASS** (最大比 0.001 / 0.002) |
| P5 A2-2 用 slim golden (P3 `--export-slim`) | block {0,15,25,27} ごとに入力 FP32・FP32 中間量・変調 `[1,3C]`・模擬 2 案の中間量/出力 + 内容ハッシュ manifest。研究機 gitignore 下 `models/anima/golden_a2_slim/` (~2.8GB 見積り)・manifest のみ commit (C++ の `SafeTensors::load_file` は全体読みのため 8.79GB を直接読ませない)。**状態 (2026-10-30)**: R-b② で slim 作成・manifest `status` = VALID (manifest は `docs/logs/anima-a2/prep/p3/slim_manifest/manifest.json`) | — | — |
| P6 (条件付き) logit 216.7 の step 特定 | P1 で step0 の block25 max が 216.7 と一致すれば閉じる。不一致なら `--logit-per-step` を golden スクリプトに追加 (既定出力 bit 不変) して GPU 1 本。**状態 (2026-10-30)**: P1 で「要」→ `0fda0b2` で `--logit-per-step` を追加し研究機で実走・**最大は step0 uncond** (「結果」P6) | — | step0 以外だった場合の新 golden 追加はユーザー決裁 (→ 最大は step0 なので字義どおりには当たらない、というのはメインセッション (開発機側) の解釈。ただし最大は uncond 側で、golden の block 内部捕捉 (step0 cond) に含まれない → uncond を A2-2 の標本に足すかは**ユーザー決裁で未決**)。→ 2026-10-30 ユーザー決裁 (依頼者申告) で決定: uncond を A2-2 の標本に**含める** (新 golden `golden_a2u` を正典に追加・「決裁点」の 2 つ目の注記) |

**部品 (C++/CUDA)**

| 小段 | 内容 | 合格 / 止める |
|---|---|---|
| K1 attention_fast 検証 | `test_attention_fast.cu` にケース追加 (カーネル無変更): self Dh128 (S=4096・B=1/2)・cross Dh128 Sk=512 (後半 zero pad)・大 logit (1 key ≈216・他 −20〜30) | 不合格ならカーネル修正は別段として再承認 |
| K2 変調の stride 対応 | `launch_ln_modulate_ld` / `launch_gated_residual_add_{f16,f32}_ld` (b*ld で読む・旧口は ld=C のラッパ)。テスト: B=2 chunk 配置 vs CPU 参照・B=1 旧口と新口 bit 一致・実モデル値域 (scale ~850・shift ~200・massive 2.7e5) | — |
| K3 FP32 SiLU | `launch_silu_f32` (exp は double・fast_math 対策・既存 `launch_silu` 不変) | double 参照 rel ≤ 1e-6 |
| K4 `launch_gemm_f32_pure` を `CUBLAS_PEDANTIC_COMPUTE_32F` に | handle の math mode 非依存化。呼び出し元は A2-1 テストのみで出荷経路に影響なし (計画の記載)。**既存関数の挙動変更** = 計画承認で了承済み | — |
| K5 BF16 ローダ + 名前表 (P2 依存) | `src/io/bf16.hpp` (bf16→f32・f32→f16 RNE・cast 0 / 不正確 / サブノーマル計数)・`src/models/anima_dit_names.hpp`・`src/infer/anima_weights.cu/.cuh` (`get_f16/get_f32`・変調系 f32・`DeviceWeights` は触らない)。テスト: bf16 全 65,536 パターン vs 独立 double 参照・名前表 685 件一致・研究機実重みで件数が A2-0 と完全一致 (7,945 / 1,180,042 / 15,198,412・重みが無ければ SKIP)。**状態 (2026-10-30)**: `6848b21` で実装・研究機 R-b① で件数一致 (「結果」R-b①)。計画からの差: デバイス重みは `.cu/.cuh` ではなく `src/infer/anima_weights.{hpp,cpp}` (C++17 の名前表を使うため・ホスト API のみ = `6848b21` 本文)・`t_embedding_norm` は §5 の timestep 経路 FP32 に従い FP32 側 (`src/models/anima_dit_names.hpp` l.13-14 のコメント) | 件数 1 件でも不一致で止める |
| K6 rope 表生成 | `src/models/anima_rope.hpp` (double・DiT t44/h42/w42・θ_h=θ_w=1e4·4^(42/40)・adapter θ=1e4 Dh64)。研究機で golden `dit_rope_cos/sin` と突合 | max\|diff\| ≤ 1e-5 (目安)・> 1e-4 で止める |
| K7 (任意・情報のみ) | 研究機で `-Dfast_math=false` 別ビルドで K1〜K3 の誤差比較。既定は変えない | — |

**順序**: ① 波 1 (開発機・並列): P1・P2・K1・K2・K3・K4・K6 実装 → pytest / 純 C++ test 緑 → Fable レビュー → commit
→ ② 研究機 R-a (CPU): P1・P2 実走 → 回収 → commit (P2 JSON)・P6 の要否確定 → ③ 波 2 (開発機): P3 / P4 / P5・K5 → レビュー → commit
→ ④ 研究機 R-b: GPU_BUSY で meson build + 全テスト (K1〜K6 新規 + 既存)・CPU で P3 / P4 / P5・K5 実重み件数・K6 golden 突合
→ ⑤ P6 (必要時のみ GPU 1 本) → ⑥ 記録 (本節に結果・record-writer → record-auditor) → A2-2 ハーネス設計案を提示。工数感 (計画の見積り): 開発 6〜8 日相当 + 研究機 2 往復。

**決裁点 (ユーザー)**: P3 / P4 の止める条件に当たった場合の方式変更・**枝出力 FP16 / FP32 の最終決定** (準備段は推奨まで)・P6 の新 golden 追加・
fast_math 既定変更・push。K4 は計画承認で了承済み。
→ 2026-10-30 ユーザー決裁 (メイン経由・依頼者申告・`c547487` 本文にも同記載): 準備段は枝出力の**推奨を出さず、数値の提示のみ**とする (上の「準備段は推奨まで」を置き換える)。
最終決定がユーザーである点は変わらず、**未決**。P3 / P4 の止める条件には当たらなかった。P6 の新 golden 追加は、決裁条件「step0 以外」の字義どおりには当たらないとメインセッションが解釈したが、最大は step0 uncond (A2-2 の標本外) で、uncond を標本に含めるかは**ユーザー決裁で未決** (「結果」P6)。
→ 2026-10-30 ユーザー決裁 2 件 (ユーザーがメインセッションに直接回答・依頼者申告・一次記録は repo 外。上の注記の「未決」2 件を閉じる):
- **① 枝出力 (枝の最終 GEMM = attn1.to_out / attn2.to_out / ff.net[2]、つまり out_proj / ff down の出力) は FP16 / FP32 を設定で切り替え可能にする。既定は FP32 (scheme_f32out)。A5 で 1 枚生成が出たら、両設定で画質・速度を比べて既定を見直す。**
  根拠の数値は「結果」R-b② = 両案とも全 12 枝 PASS。f16out の枝誤差 ÷ f32out の枝誤差 (`full/block_sim.txt` l.18-29 の chained / isolated 両方・計算は record-writer) は
  **attn1 1.3〜4.2 倍・ff 1.3〜3.1 倍・attn2 1.00〜1.13 倍** (attn2 はほぼ同じ)。
  実装の現物: 残差加算は `launch_gated_residual_add_f16_ld` / `launch_gated_residual_add_f32_ld` の両口 (`src/kernels/gated_residual_add.cuh` l.35-49)、FP32 出力 GEMM は `launch_gemm_fp16_out_f32` (`src/kernels/gemm.cuh` l.189-197) が既存。
  **切り替える設定そのものは HEAD `4e24cc7` (git 管理下) には無い・作業ツリーの未 commit 変更は対象外** (`git ls-tree -r 4e24cc7 src` に `anima_block*` が無く、`git grep -i branch_out 4e24cc7 -- src` も該当なし)。A2-2 ハーネスは slim golden の両案の模擬出力 (manifest のキー `sim_scheme_f16out_*` / `sim_scheme_f32out_*` = `docs/logs/anima-a2/prep/p3/slim_manifest/manifest.json`) で両設定を突き合わせる想定。
  Anima は出荷経路ではない (`src/server/` に Anima の参照は無い = grep で確認) ので、出荷画像のビットは変わらない。
- **② step0 uncond を A2-2 の標本に含める。** 実現方法は A2-2 計画の U0 / U1 (計画ファイル `~/.claude/plans/linear-wibbling-giraffe.md`・**版管理外**・依頼者申告):
  golden ダンプ (`scripts/dollma_dump_anima_golden.py`) に `--capture-phase uncond` を足して別プロセスで走らせ、新 golden `models/anima/golden_a2u/` を**正典に追加**する (既存 golden は置き換えない)。
  `--capture-phase` は HEAD `4e24cc7` には**無い** (`git show 4e24cc7:scripts/dollma_dump_anima_golden.py` に該当なし。本記録の時点で作業ツリーに未 commit の変更があり、そちらは本記録の対象外)。
- A2-2 ハーネス設計案 (上の計画ファイル) も 2026-10-30 にユーザー承認 (依頼者申告)。A2-2 は承認済み・着手で、A2-2 の実装は HEAD `4e24cc7` (git 管理下) には無い・作業ツリーの未 commit 変更は対象外。
- 決裁 ① の「画質・速度を比べて既定を見直す」の出典: メインセッションが「A5 (当初 A3 と誤記) で画質と速度を両方の設定で比べてから既定を決め直す」と提案し、ユーザーが「その方針で進めて、既定は FP32 で」と承認した (依頼者申告・一次記録は repo 外)。

**主なリスク (計画の記載)**: 模擬と自作カーネルの差 (fast_math・online softmax・加算順) → A2-2 の C++ vs 模擬の許容は K1〜K3 の単体誤差から設計 /
標本が step0 cond・B=1・1 prompt のみ (B≥2 は K2 の合成テスト頼み・CFG 実データは A3) / RAM (P2 / P3 / P5 は数〜十数 GB) /
embedding_gather の T5 weights 位置は A3 に持ち越し (準備段では触らない)。

**結果**: R-a (P1・P2 の研究機実走) と R-b の途中確認 R-b0 (K1〜K4・K6 のビルド + meson test)・R-b0b (レビュー是正後の再実走) (いずれも本欄末尾) を記載。P3〜P6・K5・K7 の結果は本欄に無い (P6 は未実施・他は後段で記録)。
→ 2026-10-30 追記: 波 2 の実装 (`0fda0b2`・`6848b21`・`c547487`) と研究機実走 **P6**・**R-b①** (K5 + 全テスト)・**R-b②** (P3〜P5) を本欄末尾に追加。K7 (任意) は未実施。

> 出典の書式: ログは `docs/logs/anima-a2/prep/` からの相対パスと行番号 (l.N)。R-a のログ (`p1/`・`p2/`・`ram/`・`ra.status`) は回収 commit `93ece21`、
> R-b0 のログ (`rb0/`) は `3d90899`、R-b0b のログ (`rb0b/`) は R-b0b の記録と同じ commit で入る。スクリプトの行番号は
> `scripts/dollma_anima_a2_ruler.py` / `scripts/dollma_anima_name_map.py` (いずれも `ef510d9` から HEAD まで無変更 = `git diff ef510d9 HEAD -- scripts/` が空)。
> 「算術」= record-writer がログの数値から計算した値 (スクリプトの出力ではない)。
> 2026-10-30 追記分 (波 2・P6・R-b①・R-b②) のログは `prep/p6/`・`prep/rb1/`・`prep/p3/` で、本記録と同じ commit で入る。

**R-a 実走条件**
- コード: `p1/p1.log` l.1・`p2/p2.log` l.1 に `HEAD: ef510d9`。続く l.2 は空行・l.3 が `--- (end head/status)` で、status 出力欄は空と読める。
  ただしこの見出しを書いたラッパは repo に無く、空行が `git status --porcelain` の空出力であることは一次で未確認
  (「作業ツリー clean」は `93ece21` 本文の記載 = 二次)。
- 機械・デバイス・実走日: ログに記載なし。`93ece21` 本文は「研究機 KIK-WIN-RTX58・CPU のみ・2026-10-27/28」(二次)。
- 入力: P1 = `models\anima\golden_a2\anima_io.safetensors` (`p1/p1.log` l.4)・使用キーの sha256 manifest は `p1/ruler_manifest.json` (68 キー)。
  P2 = `models\anima\split_files\diffusion_models\anima-base-v1.0.safetensors` (`p2/anima_name_map.json` l.3)。
- 走行は 2 系統: 1 回目 = `p1/`・`p2/`・`ra.status` / 2 回目 = `ram/p1/`・`ram/p2/`・`ram/ra.status` (1 回目 / 2 回目の呼び分けは `93ece21` 本文による・ログに実行時刻は無い)。
  - 出力の同一性 (開発機で `cmp` / `diff`): `p1.log`・`p1.out`・`ruler.json`・`ruler.txt`・`ruler_manifest.json` は 2 系統で**バイト同一**。
    `anima_name_map.json` は `elapsed_sec` (l.14: 1 回目 445.3 / 2 回目 304.3) の 1 行だけが異なり、他は同一。本欄は 1 回目 (`p1/`・`p2/`) の行番号で引く (2 回目も同じ行に同じ値)。
  - 所要秒・peak RAM は 2 回目 `ram/ra.status` の値を採る: P1 exit=0・**41s・2788MB** (l.1) / P2 exit=0・**307s・12664MB** (l.2)。
    2 回目の値が有効 (python プロセスの WorkingSet 最大を測った) という根拠も `93ece21` 本文 (二次) で、計測ラッパは repo に無く一次未確認。
    P2 の秒は 1 回目 449s → 2 回目 307s。2 回目はファイルキャッシュが温まっていた**疑い**があり (未確認)、307s をコスト見積りに使うと過小になりうる。
    1 回目 `ra.status` は P1 40s / P2 449s・peakRAM_MB=4 (l.1-2) で、この peakRAM は無効 (`93ece21` 本文の説明では venv ランチャーの親プロセスを測っていた・計測ラッパは repo に無く一次未確認)。
  - `p2/p2.err` は optimum の重複配布の警告 1 行のみ (l.1・2 回目も同じ)。`p1/p1.err` は空。

**P1 物差し作り直し** — 合否: **FP32 恒等式 PASS (4 block)**・止める条件 (> 1e-4) には当たらず・**P6 = 要**
- 凍結定数 (`p1/p1.log` l.5・`p1/ruler.json` l.3-7): massive = FP32 in_hidden の行 max\|x\| > **32** × median_t (行 max\|x\|)・
  合格 rel_l2 ≤ **1e-6**・止める **1e-4**・(計画からの逸脱として追加された) ulp 救済基準 8.0 (`ruler.json` `IDENT_ULP_OK`)。
- [1] FP32 恒等式 out − in vs Σ g⊙y (`p1/p1.log` l.9-12):

  | block | rel_l2 | ulp_err (要素) | rel_l2 (vs out) | verdict |
  |---|---|---|---|---|
  | b0 | 1.687e-07 | 3.36 | 1.644e-07 | PASS |
  | b15 | 3.411e-07 | 2.89 | 3.535e-08 | PASS |
  | b25 | 3.499e-07 | 3.26 | 5.979e-08 | PASS |
  | b27 | 5.766e-08 | 2.96 | 4.713e-08 | PASS |

  4 本とも `PASS(ulp)` ではなく `PASS` = rel_l2 ≤ 1e-6 の分岐で通っている (判定順はスクリプト `analyze_block` の verdict 分岐・ulp 救済は使われていない)。
- [2] massive token (`p1/p1.log` l.15-18): **該当は b15 の 12/4096 のみ** (b0 / b25 / b27 は 0/4096)。
  b15 の行 max の median 6.043e+03・最大 2.512e+05・idx 先頭 8 個 = 4, 631, 829, 958, 1020, 2046, 2812, 3368 (l.16)。gate shape は 4 block とも `[1, 1, 2048]`。
- [3] tfbf16 vs FP32・群 all の rel_l2 (4 block × 3 枝。cos・max_abs・token p99/max・rmsMAE と tfbf16 gate 版・massive / 非 massive 群は `p1/p1.log` の各 block 節):

  | 量 | b0 (l.20-37) | b15 (l.67-84) | b25 (l.114-131) | b27 (l.161-178) |
  |---|---|---|---|---|
  | out_max_abs | 3.282e+01 | 2.515e+05 | 1.448e+04 | 4.008e+04 |
  | in 行 max の median ([2] l.15-18) | 8.324e-01 | 6.043e+03 | 1.234e+04 | 8.922e+03 |
  | tfbf16 恒等式 (bf16 残差丸め量) | 1.074e-02 | 2.659e-02 | 2.283e-02 | 3.815e-03 |
  | bf16 丸め下限 (FP32 out を bf16 化) | 1.707e-03 | 1.396e-03 | 1.504e-03 | 1.652e-03 |
  | out | 1.323e-02 | 2.863e-03 | 4.812e-03 | 3.753e-03 |
  | delta (out − in) | 1.357e-02 | 2.624e-02 | 2.795e-02 | 4.574e-03 |
  | Σ (fp32 gate) | 9.456e-03 | 9.463e-03 | 1.799e-02 | 2.538e-03 |
  | attn1 y | 3.156e-03 | 5.807e-03 | 3.850e-03 | 2.085e-03 |
  | attn2 y | 7.206e-03 | 8.695e-03 | 3.169e-02 | 2.557e-02 |
  | ff y | 7.233e-03 | 5.969e-03 | 8.079e-03 | 4.723e-03 |
  | attn1 g\*y (fp32 gate) | 1.532e-03 | 3.629e-03 | 2.810e-03 | 1.800e-03 |
  | attn2 g\*y (fp32 gate) | 6.804e-03 | 8.488e-03 | 3.269e-02 | 4.083e-02 |
  | ff g\*y (fp32 gate) | 3.143e-03 | 8.798e-03 | 1.000e-02 | 6.185e-03 |

  b15 の massive 群 (12 token) では delta の rel_l2 が 9.876e-02 (l.87) で、非 massive 群 1.788e-02 (l.101) より大きい。
- **b0 仮説** (§5.2「b0 が悪く見えるのは、残差が小さく枝の誤差が露出する唯一の block だから」= 推測) に対してログが示す範囲:
  - スクリプトは b0 仮説の自動判定を出さない (`p1/p1.log` l.212-213 の [5] 判定は恒等式と P6 のみ)。以下は上表の数値の読みで、合否基準は計画に無い。
  - b0 の枝 y の rel_l2 は 3.156e-03〜7.233e-03 で、他 3 block の枝 y (2.085e-03〜3.169e-02) の範囲内 = **枝の誤差が b0 だけ大きいわけではない**。
  - out / delta の rel_l2 比 (算術): b0 0.97・b15 0.11・b25 0.17・b27 0.82。b0 では delta の誤差がほぼそのまま out に出ている
    (in による希釈がほぼ無い)。言えるのはここまで。
  - ★delta の誤差は枝の誤差だけではない: tfbf16 の delta には bf16 の残差加算丸めが入る (tfbf16 恒等式 = tfbf16 側の out − in と Σ g⊙y の不一致・
    `dollma_anima_a2_ruler.py` l.329-332)。b0 では残差丸め量 1.074e-02 (l.21) と Σ (tf gate) 9.962e-03 (l.27) が同程度で、
    out 1.323e-02・delta 1.357e-02 (l.25-26) は両者が混ざった値。よって「**枝の**誤差が露出」とは言えない (§5.2 の文言のうち「残差が小さく、delta の誤差が out に露出する」までがログと整合)。
    計画方式 (§5) は FP32 残差なので、この丸め分は C++ 側では出ない前提 (計画の前提であって未実測)。
  - 代理指標の注意: in の大きさ (行 max の median・絶対値) から比 (相対量) は予測できない。b27 は median 8.922e+03 (l.18) と大きいのに比 0.82
    (out 3.753e-03・delta 4.574e-03・l.166-167)。in の絶対値が小さいことを b0 の比の説明に使っていない。
  - 「**唯一の** block」の部分は支持されない: b27 も比 0.82。
- [4] block25 attn1 logit (step0 cond・オフライン = q/k_normed + RoPE) (`p1/p1.log` l.209-210・`p1/ruler.json` l.1728-1750):
  オフライン max **216.1411** (head, q, k) = (13, 1851, 64)・min −14.3237 / golden running max (全 step・meta) **216.7466**・min −19.5520。
  オフライン max < running で一致せず → スクリプトの判定は「M0 < running = 最大は別 step か uncond (P6 要)」(l.210)・`p6_state` = **要**。
  (判定規則 = `run` の logit 判定・許容 `LOGIT_MATCH_RTOL` 1e-4 (l.46): max が running max を許容超で上回るか min が running min を許容超で下回れば STOP (RoPE 適用 / layout の推定誤り)・max が許容超で下回れば「要」。STOP には当たっていない。)
  - **P6 (GPU 1 本で step 特定) は未実施**。step0 以外だった場合の新 golden 追加はユーザー決裁で、**未決**。
    最大がどの step / cond・uncond かはまだ分からない (スクリプトの文言は候補を述べたもので、特定ではない)。
    → 2026-10-30 P6 実走済み: step0 cond の in-graph 最大はオフライン値と一致・最大 216.7466 は **step0 uncond** (本欄末尾「P6」)。上の 2 文は R-a 時点の記録として残す。
  - ★「要」はオフライン計算の正しさを検証していない: 判定は**超過だけを STOP にする非対称**で (`dollma_anima_a2_ruler.py` l.448-456)、
    オフライン計算 (RoPE 適用・layout は `ef510d9` 本文で「推定のまま」) が誤って下振れしても「要」になる。
    オフライン計算が正しいと言えるのは、**in-graph の step0 cond の最大がオフライン値 216.1411 と許容内で一致するときだけ**である
    (スクリプトは running max / min としか比べておらず (l.453-456)、step0 cond の in-graph 値とは比べていない)。
    したがって P6 では **step0 cond の in-graph 最大と 216.1411 の一致を必須の確認**とし、一致しなければ、全体の最大がどの step / cond・uncond にあるかに
    かかわらずオフライン計算 (RoPE 適用 / layout) の誤りとする。一致した場合に限り、216.7466 の所在 (step0 以外の step か uncond) をスクリプトの文言どおりに読む
    (2026-10-30 の再監査指摘による読み方。P6 の手順 (§5.3 計画表の P6 行) への反映は P6 着手時)。
    → この確認は `0fda0b2` で `--logit-per-step` の出力 `check_step0_cond_vs_offline` として実装された (`scripts/dollma_dump_anima_golden.py` の `StepLogitProbe` と json 化関数・state = match / mismatch / n/a)。

**P2 名前対応表** — 合否: **PASS** (全件 bf16 bit 一致)・止める条件 (名前変換以外の処理) には当たらず
- 規則被覆 **685/685**・未対応 0・衝突 0 (`p2/p2.log` l.4)。bf16 bit 一致 **685/685** (l.5・`p2/anima_name_map.json` l.11 `n_bit_exact`)・PASS (l.6)。
- 接頭辞: on-disk (Cosmos) 側の 685 件はすべて `net.` 始まり (JSON `map` のキー・例 `net.blocks.0.adaln_modulation_cross_attn.1.weight` = JSON l.16)。
  ログ / JSON の `{'core': 'core.', 'llm_adapter': 'llm_adapter.'}` (l.5・JSON l.7-10) の `core` / `llm_adapter` は**スクリプト内部の root ラベル**で、on-disk の接頭辞ではない
  (`dollma_anima_name_map.py` l.43 `ONDISK_PREFIX = "net."`・`cosmos_to_diffusers` l.76-95 が `net.` を外して root を決める・`detect_prefixes` l.131-145 が root ごとの diffusers 側接頭辞を候補から自動検出)。
  実際の写像は `net.blocks.N.*` と `net.<top>` → diffusers **`core.*`** (`blocks` → `transformer_blocks` 等の書き換え込み)・`net.llm_adapter.*` → diffusers **`llm_adapter.*`** (残りの属性名は同一)。
  件数 (算術・JSON `map` を開発機で集計): `core.*` 行き 567・`llm_adapter.*` 行き 118 (計 685)。
- 1:1: on-disk 685・diffusers state_dict 685 (JSON l.4-5)・diffusers 側にだけある名前 0 件 (`diffusers_only` = [] ・JSON l.13)・`fails` = [] (JSON l.12)。
  (注: ログ l.5 の「685 件 1:1」は表示用 f-string の固定文字列 (`dollma_anima_name_map.py` l.282) で計算値ではない。1:1 の根拠は上の JSON の値。)
- 名前変換以外の処理 (reshape・分割・転置) の有無: **無し**。検証は対応先ごとに 存在 → 形状一致 → dtype 一致 → bf16 を int16 で view した `torch.equal` の順に行い、
  どれか 1 つでも外れれば `fails` に理由付きで入る (`verify_against_state_dict`・l.148-186)。`fails` が空なので、685 件すべて同形状・同 dtype・bit 一致。
- diffusers 側の state_dict は diffusers_anima で bf16 のまま CPU load した transformer のもの (`load_diffusers_transformer_sd`・l.199-211)。
- 対応表の JSON (`p2/anima_name_map.json`) は `93ece21` で commit 済み (計画の「JSON を commit」)。

**R-b0 (R-b の途中確認・K1〜K4・K6 = `8b1f92c` のビルドと meson test)** — **R-b の完了ではない** (K5・波 2 (P3 / P4 / P5) は未実装の段階での途中確認)
> 出典: `docs/logs/anima-a2/prep/rb0/` (6 ファイル: `compile.log` / `meson_test.log` / `testlog.txt` / `groupnorm_solo.log` / `k6_golden_golden_a2.log` / `k6_golden_golden.log`)。

- 実走条件: 機械は `testlog.txt` の継承環境 `COMPUTERNAME=KIK-WIN-RTX58`・`SSH_CONNECTION` あり (l.3)。日時 2026-10-30T19:31:42 は `testlog.txt` l.1 で、
  これは**単独再実行 (groupnorm) の testlog** (meson は testlog.txt を上書きするため、62 本走行の testlog は残っていない)。
  研究機 HEAD `93ece21` (`ef510d9..anima-a2` を bundle で同期・ff-only)・研究機での修正 commit 0・前後の `git status --porcelain` 空・`GPU_BUSY.txt` 削除は
  **実行者報告 (二次)**。62 本走行と groupnorm 単独のログ (`compile.log`・`meson_test.log`・`testlog.txt`・`groupnorm_solo.log`) に HEAD・porcelain の記載は無い
  (K6 golden 別走の `k6_golden_*.log` には l.1-2 にある・下の小項目)。
- ビルド: `compile.log` に `FAILED` 0 件・`[94/95] Linking target src/test_cli_generate.exe` (l.1257) まで出力・続く meson test が `ninja: no work to do` (`meson_test.log` l.2)。
  exit code はログに記載なし (compile exit 0 は実行者報告)。`fast_math: --use_fast_math (cuda) 有効`・`nvcc 13.3.33`・`sm_120` (`compile.log` 冒頭の meson 設定出力)。
- meson test (並列・`meson_test.log`): **62 本中 OK 61 / FAIL 1** (l.110-111)。
  - FAIL = **groupnorm** (l.23): 数値テスト (known / random / affine / inplace / edges / mb_parity / mb_bitexact / silu BIT-EXACT) は全 PASS (l.30-52) で、
    落ちたのは multi-block 帯域ゲート `multi-block BW 244.173 GB/s < 300 GB/s (gate)` (l.57・l.62)。
  - 単独再実行: `groupnorm_solo.log` で 1/1 OK (l.4-7)・同じ bench は **468.114 GB/s** (`testlog.txt` l.39)。
  - groupnorm のソース・閾値は無変更: `git log ef510d9..93ece21 -- src/kernels/groupnorm.cu src/tests/test_groupnorm.cu` は空・閾値 300 は `src/tests/test_groupnorm.cu` l.752。
    原因は**未確定**。並列実行の負荷という見方は推測で (並列 244.173 / 単独 468.114 の対比以上の切り分けはしていない)、反証側の一次データもある:
    A2-1 の並列 meson test (HEAD `7c9462e`) では同じゲートが **443.11 GB/s で PASS** (`docs/logs/anima-a2/a2-1/testlog.txt` l.458・l.462・`a2-1/test1.log` l.29 で groupnorm OK)。
    並列実行でも通ったり落ちたりする flaky なゲートの可能性がある (これも推測)。
  - K 部品の test (`8b1f92c` が触った test): K1 `attention_fast` OK (l.81)・K2 `ln_modulate` OK (l.25)・`gated_residual_add` OK (l.67)・K3 `activation` OK (l.21)・
    K4 `gemm_f32out` OK (l.76)・K6 `anima_rope` OK (l.13)。OK の test は stdout が `meson_test.log` に出ないため、ケース別の値はこのログからは読めない。
    → 後日判明: K2 の「B=1 旧口と新口 bit 一致」テストはこの時点では**自己比較**で、合格基準を検証していなかった (下の R-b0b)。上の「OK」は記録として残す。
  - ★K6 の **golden 突合 (`dit_rope_cos/sin`) は走ったか未確認**: `test_anima_rope.cpp` の `test_golden` は `DOLLAMA_ANIMA_GOLDEN` 未設定なら `[SKIP]` で抜けて OK になる (l.246-252)。
    62 本走行の環境はログに無く、単独再実行の継承環境 (`testlog.txt` l.3) にも `DOLLAMA_ANIMA_GOLDEN` は無い。§5.3 K6 の合格 (golden と max\|diff\| ≤ 1e-5) は**未判定**として扱う。
    → **2026-10-30 の別走で golden 突合を実行・K6 合格** (下の小項目)。上の「62 本走行で走ったか未確認」は 62 本走行についての記録として残す。
  - **K6 golden 突合 (別走・`rb0/k6_golden_golden_a2.log` / `rb0/k6_golden_golden.log`)**: 各ログ冒頭 (l.1-4) に HEAD `93ece21e7e6c8b5005e4e54986debdd58f2a8255`・
    `porcelain: []`・`DOLLAMA_ANIMA_GOLDEN` のパス・date (2026-10-30T19:42:54 / 19:42:57 +09:00)・host `KIK-WIN-RTX58` (ラッパ出力なので HEAD・porcelain はここでは一次)。
    golden は 2 本: `models\anima\golden_a2\anima_io.safetensors` と `models\anima\golden\anima_io.safetensors` (各 l.3)。`meson test anima_rope` 1 本ずつ (ビルドは `ninja: no work to do`・l.6)。
    - 結果は 2 本とも同一: `[golden] shape cos=[4096,128] elements=524288` (l.15)・**max\|diff\| = 2.08616e-06** at flat index 7852 (row 61, col 44) (l.16)・
      `[test_anima_rope] ALL PASSED` (l.17)・1/1 OK (l.19, l.22-23)・WARN 行なし。
    - max\|diff\| は cos と sin の両方の差の最大 (`src/tests/test_anima_rope.cpp` l.273-284)・判定は > 1e-4 で FAIL / > 1e-5 で WARN (l.287-294)。
      2.08616e-06 は計画 K6 の目安 ≤ 1e-5 以内 = **K6 合格** (止める条件 > 1e-4 には当たらず)。
    - 純 C++ test (CUDA 不要) のため `GPU_BUSY.txt` は立てていない (実行者報告)。
  - 既知例外 (§5.1 の `tokenizers.dll` SKIP 2 本・`scheduler` TIMEOUT): `scheduler` は OK 26.92s (l.89) で TIMEOUT は出ていない・`meson_test.log` に meson 判定の SKIP / TIMEOUT 行は無い。
    ただし `tokenizers.dll` の `[SKIP]` は過去も exit 0 = OK 扱いの test 内出力で、OK test の stdout はこのログに出ないため、`text_conditioner` (l.4)・`txt2img` (l.102) が今回内部で SKIP したかは**ログからは不明**
    (「今回出ず」は実行者報告)。

**R-b0b (コードレビュー指摘の是正 3 本 → 研究機で再実走)** — **R-b の完了ではない** (K5・波 2 は未実装のまま)
> 出典: `docs/logs/anima-a2/prep/rb0b/` (9 ファイル: `run_rb0b.ps1`・`compile.log`・`meson_test.log`・`testlog.txt`・`solo_ln_modulate.log`・`solo_gated_residual_add.log`・
> `k6_ok.log`・`k6_missing.log`・`DONE`)。うち `Hdr` を通る 6 本 (`compile.log`・`meson_test.log`・`solo_*.log` 2 本・`k6_*.log` 2 本・`run_rb0b.ps1` l.12-31) は
> 冒頭 l.1-4 に `HEAD=c777281`・`porcelain=[]`・date・`host=KIK-WIN-RTX58` (ハーネス `run_rb0b.ps1` l.6-10 の `Hdr` が `git rev-parse` / `git status --porcelain` を書く = 一次)・
> 末尾に exit code。`testlog.txt` (meson が書いたログの複写・冒頭は `Log of Meson test suite run on 2026-10-30T20:01:10…`) と `DONE` には HEAD も exit code も無い。

- **レビュー**: `8b1f92c` の Opus コードレビュー (機能バグ 0 = 依頼者申告・レビュー原文は repo 外)。指摘に対する是正 commit 3 本 (本文と diff は開発機で確認):
  - `e839f7b` (K2): `8b1f92c` で旧口 `launch_ln_modulate` は `launch_ln_modulate_ld(..., C, ...)` を呼ぶだけのラッパになり (`8b1f92c:src/kernels/ln_modulate.cu` l.92-102)、
    `test_ln_modulate_ld_old_vs_new` は同じカーネルを同じ引数で比べる**自己比較** (必ず通る) だった (`8b1f92c:src/tests/test_ln_modulate.cu` l.173-195・gated_residual_add も同型と `e839f7b` 本文)。
    是正 = `7c9462e` 時点の旧カーネル本体をテスト内の `frozen_7c9462e` 名前空間に凍結コピーし、現行の旧口・`_ld` 口 (ld=C) と memcmp で比較 (自己比較テストは削除)。
    凍結コピーと `7c9462e` の関係: 依頼者 (メインセッション) が該当行を突き合わせて確認したと申告。テスト内コメント (`test_ln_modulate.cu` l.179・`test_gated_residual_add.cu` l.151) は
    R-b0b 実走時 (`c777281`) には「そのまま写している」と書いていたが**不正確**で、`ca84c49` (コメントのみの変更・diff で確認) で「カーネル本体と起動部を写している」に直った。record-auditor の diff (`git show 7c9462e:src/kernels/{ln_modulate,gated_residual_add}.cu`
    vs テスト内 `frozen_7c9462e`・コメント除去) と record-writer の行集合の突き合わせ (両方向) で一致した内容:
    - 凍結コピーに**無い**もの: ln_modulate = `LNM_MAX_C` (12256) 定数・`B/T/C <= 0` の早期 return・`C > LNM_MAX_C` の throw /
      gated_residual_add = `B/T/C <= 0` の早期 return と f16 / f32 の公開ラッパ (`launch_gated_residual_add_f16/_f32`)。ほかに両方で名前空間の行・ln_modulate の起動関数への `static` 付与が異なる。
    - **カーネル本体は一致**。凍結コピーが include する `kernels/dit_reduce.cuh`・`kernels/utils.cuh` は `7c9462e..HEAD` で無変更 (`git diff --stat` が空)。
    - 差はガード行とラッパの省略だけで、テストケースはすべて B, T, C > 0 かつ C ≤ 12256 (= `LNM_MAX_C` ちょうどまで・throw 条件は `C >` なので掛からない) の
      ガードに掛からない範囲なので、bit 一致の結論は変わらない。
  - `89aaa9f` (K6): `DOLLAMA_ANIMA_GOLDEN` が設定されているのに golden を読めない場合、旧版は `[SKIP]` で抜けていた → `check(false, ...)` で FAIL に (未設定時のみ SKIP)。
    R-b0 の K6 golden 別走 (`93ece21`) は読めて数値を出しているので、この変更の影響は受けない。
  - `c777281`: コメントのみ (`gemm.cuh` の COMPUTE_32F → PEDANTIC・`test_activation.cu` の abs 1e-44 → FLT_MIN を実装に合わせる)。
- ビルド: `compile.log` l.1148 `compile exit=0` (`FAILED` 0 件)。
- meson test (`meson_test.log`): **62/62 OK・Fail 0** (l.71-72)・`meson test exit=0` (l.75)。K 部品: `anima_rope` (l.18)・`activation` (l.25)・`ln_modulate` (l.30)・
  `gated_residual_add` (l.39)・`gemm_f32out` (l.42)・`attention_fast` (l.50) すべて OK。`testlog.txt` は今回は 62 本走行の全出力 (`run_rb0b.ps1` l.18 で meson test 直後に複写)。
  - groupnorm も OK (l.33)・帯域ゲートは **384.15 GB/s** で PASS (`testlog.txt` l.486・l.490)。R-b0 の FAIL (244.173) とあわせ、並列実行で通ったり落ちたりする見方を補強するが、原因は未確定のまま。
  - 既知例外: `tokenizers.dll` の `[SKIP]` が `text_conditioner` (`testlog.txt` l.12) と `txt2img` (l.1677) で出ている (いずれも OK 扱い)。`scheduler` は OK 20.81s (`meson_test.log` l.54)。
  - meson 走行では `DOLLAMA_ANIMA_GOLDEN` が未設定で K6 の golden 突合は `[SKIP]` (`testlog.txt` l.157)。golden 突合は下の単独実行で見ている。
- **K2 bit 比較 (単独実行)**: `solo_ln_modulate.log` l.12-37 = **13 ケース × 2 口 (旧口 / `_ld` 口 ld=C) = 26 件 全 PASS**・
  `solo_gated_residual_add.log` l.11-54 = **11 ケース × 2 口 × y 型 2 (f16-y / f32-y) = 44 件 全 PASS**。いずれも `frozen(7c9462e) vs ...` の memcmp。
  ケースは B=1 / 2 / 3・C は ln_modulate が 1〜12256・gated_residual_add が 1〜4097 (いずれも 256 境界の前後を含む・`solo_ln_modulate.log` l.12-37 / `solo_gated_residual_add.log` l.11-54)。両 test とも `ALL PASSED`・exit=0 (ln_modulate l.39-40 / gated_residual_add l.56-57)。
  meson 走行の `testlog.txt` にも同じ `frozen(7c9462e)` 行が 70 件ある。
  → §5.3 K2 の「B=1 旧口と新口 bit 一致」は、R-b0 時点では自己比較で**未検証**だったが、R-b0b で `7c9462e` 凍結版との比較により**検証済み** (B=2 / 3 も含む)。
- **K6 正常系 / 異常系 (単独実行・`test_anima_rope.exe`)**:
  - `k6_ok.log` (golden = `models\anima\golden\anima_io.safetensors`・`run_rb0b.ps1` l.25): max\|diff\| = **2.08616e-06** (l.10)・`ALL PASSED`・exit=0 (l.11-12)。golden_a2 では今回走らせていない。
  - `k6_missing.log` (存在しないパス `...\golden\nonexistent.safetensors`・`run_rb0b.ps1` l.29): `FAIL: cannot read dit_rope_cos_f32 / dit_rope_sin_f32 from ...` (l.9)・`FAILED (1)`・**exit=1** (l.10-11)
    = `89aaa9f` の「設定済みで読めなければ FAIL」が効いている。
- GPU_BUSY.txt の扱いはログに無い。

**波 2 の実装 (開発機・2026-10-30)** — 本文と stat は開発機で `git show` により確認。レビューの原文は repo 外で、「レビュー通過・指摘是正済み」は各 commit 本文の記載 (二次)。
- `0fda0b2` (P6 用): `scripts/dollma_dump_anima_golden.py` に `--logit-per-step` (block25 attn1 の SDPA 呼出だけを包み、step × cond/uncond ごとに RoPE 後 logit の max / min と位置を記録・フラグ OFF の既定出力は不変) と
  step0 cond のオフライン値照合 (rtol 1e-4・実行条件が golden と違えば n/a)。テスト `scripts/tests/test_dollma_dump_anima_golden_logit_step.py`。
- `6848b21` (K5): `src/io/bf16.hpp`・`src/models/anima_dit_names.hpp`・`src/infer/anima_weights.{hpp,cpp}` とテスト 3 本 (`test_anima_bf16`・`test_anima_dit_names`・`test_anima_weights`)。
  本文に「開発機: anima_weights は未コンパイル (研究機 R-b① で初ビルド)・実重みでの計数一致は未検証」。
- `c547487` (P3〜P5): `scripts/dollma_anima_block_sim.py` とテスト `scripts/tests/test_dollma_anima_block_sim.py`。本文に「実重み・実 golden での実走は未実施 (研究機 R-b②)」。
- ユーザー決裁 (2026-10-30・メイン経由・依頼者申告。`c547487` 本文にも同記載): ② に massive 群の判定を加える / 枝出力の推奨は出さず数値提示のみ (計画表 P3 行・「決裁点」の注記)。
  P4 の止める条件の読み方 (f16path・どちらかの scheme で比 ≥ 0.5 なら STOP) は開発機側の解釈で、ユーザー決裁ではない (計画表 P4 行)。

**P6 (logit 最大の step 特定・研究機 GPU)** — 判定: **step0 cond の in-graph 最大 = オフライン値 (一致)**・**全体の最大は step0 uncond** → 新 golden 追加の決裁条件 (step0 以外) には字義どおりには当たらない (メインセッション (開発機側) の解釈)。ただし uncond は A2-2 の標本外で、標本に含めるかは**ユーザー決裁で未決** (下の「標本との関係」)
> 出典: `p6/` (ハーネス `p6run.ps1`・`p6_first.log` / `p6_first/`・`p6_full.log` / `p6_full/`)。各ログ l.1-3 に `HEAD=0fda0b2139b3…`・`porcelain=[]`・date・`host=KIK-WIN-RTX58` (ハーネス l.9-11 が git から書く = 一次)。
- 走行 2 本 (`p6run.ps1` l.14・`--logit-per-step --no-vae-check`・`--device cuda`): `first` = `--denoise first` (1 step・2026-10-30T21:18:44) / `full` = `--denoise full` (30 step・21:23:22)。
  実行条件 (`p6_full/anima_logit_per_step.json` `conditions`): seed 1234・fp32・prompt p2・1024・30 step・sigma simple・cfg 4.0。両走とも exit=0 (`p6_first.log` l.34 / `p6_full.log` l.63)・GATES ALL PASS。
- **step0 cond vs オフライン** (`p6_full.log` l.40・`p6_first.log` l.11 も同値): state = **match**・in-graph 最大 **216.1410** / オフライン (P1 `ruler.json`) **216.1411** (差 −4.18e-05)・
  位置 (batch, head, q, k) = (0, 13, 1851, 64) = オフラインの (13, 1851, 64) と一致 (`position_match: True`)。
  → §5.3 P1 の「P6 の読み方」に照らし、**P1 のオフライン計算 (RoPE 適用 / layout) は誤りと判定されない** (一致したので、216.7466 の所在をスクリプトの文言どおりに読む)。
- **全体の最大 (所在)** (`p6_full.log` l.41・json `overall_max`): **step0 uncond**・**216.7466** (216.74655)・位置 (0, 13, 624, 2432)・golden running max との差 −4.85e-05 (参照定数 `GOLDEN_RUNNING_B25_ATTN1` が小数 4 桁丸めの 216.7466 = `scripts/dollma_dump_anima_golden.py` l.483 なので、丸め幅 5e-05 以内の差)。
  60 行 (30 step × cond/uncond) の max の上位 (json `rows` を開発機で並べ替え): step0 uncond 216.7466 > step1 uncond 216.3202 > step0 cond 216.1410 > step1 cond 216.0131。
- **全体の最小** (json `overall_min`): **step28 cond**・−19.552 (−19.55201)・位置 (0, 4, 869, 3573)・golden running min との差 −1.15e-05 (同じく参照定数 −19.5520 の 4 桁丸め内の差・同 l.483)。step 番号は 0 始まり
  (スクリプトの tag は `(i, "cond"/"uncond")`・進捗表示は `step {i+1}/{n}` = step28 は `p6_full.log` の「step 29/30 sigma=0.1772」の step)。次点は step28 uncond −19.5358。
- 副産物: `full` 走は新しい golden 一式 (研究機 `E:\Develop\dollama-runs\anima-a2\prep\p6\p6_full\anima_io.safetensors`・613.8 MB・`p6_full.log` l.48) を書いたが、**正典化していない**・開発機へは回収していない
  (回収したのは `anima_golden_meta.json` と `anima_logit_per_step.json` のみ)。
- **標本との関係** (2026-10-30 監査指摘で追記): golden の block 内部捕捉は **step0 cond のみ** (`scripts/dollma_dump_anima_golden.py` l.1372 = cond 側の `dit(..., is_first)`・l.1384 = uncond 側は capture 引数 `False`)。
  slim golden (R-b②) の block 抜粋も golden_a2 の捕捉から取っており、manifest のキー (`dit_b25_*_f32` 等) に uncond 側は無い。→ **A2-2 の標本は最大 logit の入力 (step0 uncond・位置 (13, 624, 2432)) を含まない**。
  cond の最大 216.1410 と uncond の 216.7466 の差は約 0.28% (算術)。決裁条件「step0 以外だった場合の新 golden 追加」に字義どおりには当たらない、というのはメインセッション (開発機側) の解釈で、
  **uncond を A2-2 の標本に含めるか (= P6 の副産物 golden 等を足すか) はユーザー決裁事項として未決** (メインセッションがユーザーに諮る)。
  → 2026-10-30 ユーザー決裁 (依頼者申告) で決定: uncond を A2-2 の標本に**含める**。実現は A2-2 計画の U0 / U1 (`--capture-phase uncond` を別プロセスで走らせ新 golden `models/anima/golden_a2u/` を正典に追加・既存は置き換えない・「決裁点」の 2 つ目の注記)。上の「含まない」「未決」は当時の記録。
- 所要: first 272.8s (うちロード 227.1s・`p6_first.log` l.5) / full 119.3s (ロード 12.9s・`p6_full.log` l.5)。
  VRAM: `peak_vram_used_MiB` = 11655 (first) / 11629 (full) (各ログ末行)。nvidia-smi 0.5 秒ポーリングの **GPU 全体の used** (他プロセス含む・`p6run.ps1` l.13) で、**見積りの分母にしない**。
- GPU_BUSY.txt の扱いはハーネスに無い (`p6run.ps1` は作成・削除していない)。

**R-b① (K5 + 全テスト・研究機 HEAD `6848b21`)** — 合否: **meson test 66/66 OK**・**K5 実重み件数が test の期待値と完全一致**
> 出典: `rb1/` (ハーネス `wrap_a.ps1` = 再設定 + ビルド / `wrap_b.ps1` = meson test 全体 → 単独 5 本 → 異常系 2 本)。`Hdr` を通る各 `*.log` は l.1-4 に `HEAD=6848b21`・`porcelain=[]`・date・`host=KIK-WIN-RTX58`
> (ハーネスが git から書く = 一次)・末尾に exit。`A_DONE` / `B_DONE` は完走の印 (`DONE` 1 行)。
- 再設定・ビルド: `reconfigure.log` exit=0 (l.99・`nvcc 13.3.33`・`fast_math: --use_fast_math (cuda) 有効`・`sm_120`)・`compile.log` exit=0 (l.19)・`FAILED` 0 件。
  `[1/7]` で `infer_anima_weights.cpp.obj` をコンパイル (開発機では未コンパイルだった = `6848b21` 本文)・警告は C4996 (`getenv`) 2 件のみ。
- meson test 全体 (`meson_test_all.log`・`DOLLAMA_ANIMA_GOLDEN` = `models\anima\golden\anima_io.safetensors`・`DOLLAMA_ANIMA_WEIGHTS` = `anima-base-v1.0.safetensors` を設定 = `wrap_b.ps1` l.6-8):
  **66 本中 OK 66・Fail 0** (l.75-76)・exit=0・350.6s (l.79)。meson 判定の SKIP / TIMEOUT 行は無い。
  test 内部の `[SKIP]` 出力の有無は、OK test の stdout がこのログに出ず testlog も回収していないため**ログからは不明**。
  - groupnorm も OK (l.39)。帯域の値は testlog を回収していないため読めない (R-b0 の並列 FAIL・原因未確定は変わらない)。
- **K5 実重み件数** (`single_anima_bf16.log` l.14-15): `RESULT real_weights: PASS` cast_zero **7,945** (FP32 経路 **1,847** / FP16 経路 **6,098**)・cast_inexact **1,180,042**・
  subnormal **15,198,412**・zeroing **14,703**・numel **2,091,068,928**。判定は test 内の等値比較 (`src/tests/test_anima_bf16.cpp` l.359-369: 上記に加え exact_zero 376・nonfinite / gt_fp16max / cast_inf 0)。
  全体値は A2-0 の summary (`docs/logs/anima-a2/a2-0/anima_weight_range_summary.txt` [全体]) と同値。経路別の内訳 1,847 / 6,098 は A2-0 summary に無く、§5.2 の種別集計の値と同じ。
  bf16 全 65,536 パターンの decode・f32→f16 RNE 照合も不一致 0 (l.11-12・日本語部分は文字化け)。
- 名前表 (`single_anima_dit_names.log` l.11): names **685**・json 685・diffusers_match 685・**FP32 173 / FP16 512**。
- デバイス重み (`single_anima_weights.log` l.11): tensors 685 (f32 173 / f16 512)・elems 2,091,068,928・**bit_mismatch 0**・shape_mismatch 0・extra_keys 0・
  f16 3617.4MB + f32 742.0MB = **total 4359.4MB** (載せた重みのバイト数)・vram_delta 4362.0MB (test が測った VRAM の差分)。
- K6 golden 突合 (`single_anima_rope.log` l.16-17・golden = `models\anima\golden`): max\|diff\| **2.08616e-06**・ALL PASSED (R-b0 / R-b0b と同値)。`anima_te` 単独も OK (`single_anima_te.log`)。
- 異常系 (`DOLLAMA_ANIMA_WEIGHTS` = 存在しないパス・`wrap_b.ps1` l.16-21): `anima_bf16` = `RESULT FAIL (fail=1, real_weights=RUN)`・exit=1 (`neg_anima_bf16.log` l.16・l.29) /
  `anima_weights` = `RESULT FAIL (load or CUDA error)`・exit=1 (`neg_anima_weights.log` l.12・l.25) = 「設定済みで読めなければ FAIL」が効いている。
- GPU_BUSY.txt の扱いはハーネスに無い (`wrap_a.ps1` / `wrap_b.ps1` は作成・削除していない)。

**R-b② (P3〜P5・研究機 HEAD `c547487`・CPU)** — 合否: **PASS** (exit 0)・① PASS・② 両案とも全 12 枝 PASS (`branch_label` = both_all_pass)・P4 PASS・slim VALID
> 出典: `p3/` (ラッパ `run_sim.ps1`・`pytest.log`・`smoke.log` / `smoke/`・`full.log` / `full/block_sim.txt`・`full/block_sim.json`・`slim_manifest/manifest.json`)。
> `smoke.log` / `full.log` は l.1-4 に `HEAD: c547487…`・`porcelain: []`・date・host・cmd、末尾に exit・秒・peak working set と実行後の HEAD / porcelain (ラッパ l.12-15・l.26-27 = 一次)。
> 値は `full/block_sim.txt` の行で引く (`full.log` の stdout 部と同内容)。
- 事前 pytest (`pytest.log` l.1・l.12): HEAD `c547487`・porcelain []・2026-10-30T22:02:57・`(pytest pip-installed into venv)` = **研究機 venv に pytest を追加した環境変更あり**・**71 passed**・exit 0。
  l.1 の見出し行の生成元 (ハーネス) は未回収で不明 (ラッパ `run_sim.ps1` の出力形式とは異なる)。対象ファイル・`DOLLAMA_REQUIRE_DIFFUSERS=1` の設定はログに記載が無い (実行者報告)。71 は `test_dollma_anima_block_sim.py` の test 関数 70 本 + parametrize 1 本の増分と同数 (算術)。
  skipped 0 なので、diffusers が無いと SKIP する構造一致 test (`test_fp32_matches_diffusers_cosmos_block`・diffusers の `CosmosTransformerBlock` vs 模擬 fp32 で rel_l2 < 1e-5) も SKIP されていない。
- スモーク (`smoke.log`・`--blocks 25 --modes fp32 --smoke`): exit **4** = INCOMPLETE (想定どおり・スモークは合否を出さない)・22.8s・peak working set 5.21。
  ★実行者報告: ラッパの不具合で 1 回目のスモークが全モードで走り、その結果は破棄した。**回収ログにはこの 1 回目の痕跡は無い** (`smoke.log` はモード fp32 のみの走行)。
- 本走 (`full.log`・`--export-slim models/anima/golden_a2_slim`・2026-10-30T22:10:59): exit **0**・**384.9s**・**peak working set 11.51** (l.114・単位はラッパの `/1GB` = 2^30 byte・python プロセスの PeakWorkingSet64 の最大)。実行後も HEAD 同一・porcelain [] (l.115)。
  modes = fp32 / scheme_f16out / scheme_f32out / bf16_fr / fp32_wrt_{all,f16path,gemm}・inputs = chained / isolated・block {0, 15, 25, 27} (`block_sim.txt` l.2-3)。
- **① fp32 vs golden 全中間量** (`block_sim.txt` l.6): 最大 rel_l2 **3.685e-06** at b25/chained/attn2_out (合格 ≤ 1e-5 / 停止 > 1e-3) → **PASS**。
- **② 枝誤差 (群 all・FP32 gate 版の物差し)** (`block_sim.txt` l.16-29・比較表 [4b] l.59-83): scheme_f16out・scheme_f32out とも **全 12 枝 (4 block × 3 枝) × 2 入力で PASS**。
  余裕 (sim / 物差し・小さいほど余裕): **f16out x0.03〜x0.13 / f32out x0.01〜x0.13** (最大はどちらも b25 attn2)。
  - **massive 群** (b15 のみ・`block_sim.txt` l.31-43 の [2b] と [4b]): f16out x0.04〜x0.06 / f32out x0.02〜x0.06 で **PASS**。b0 / b25 / b27 は massive token が無く `m=-` (P1 [2] と整合)。
  - 判定 (`block_sim.txt` l.57-58): `c1` PASS・`c2` PASS・overall PASS・`neither_ok` []・`branch_label` = **both_all_pass** (「事実ラベル (推奨ではない・FP16/FP32 の選択はユーザー)」)。
  - 参考 `bf16_fr` (判定対象外): x0.56〜x1.36 で、物差しを超える枝が多い (例 b25 attn2 x1.36)。bf16_fr vs P1 tfbf16 の同条件整合 y rel_l2 は l.50-53。
  - 残差に対する量 [2c] (chained・`block_sim.txt` l.45-49): out の rel_l2 は f16out 3.395e-05 (b15)〜7.241e-04 (b0) / f32out 2.454e-05 (b15)〜2.387e-04 (b0)・物差し 2.863e-03〜1.323e-02。
- **P4 重み往復** (`block_sim.txt` l.84-90): verdict **PASS** (f16out / f32out とも・判定は集合 f16path)。比 (往復だけの誤差 / scheme 誤差) の最大 = **f16out 0.001 / f32out 0.002** (3 集合とも同じ丸め値)・flagged なし (止める 0.5)。
  - wrt_all と wrt_f16path の差 (= 変調 linear 重みの往復の寄与・`block_sim.txt` l.91-102): **6.5e-08〜2.0e-06** (最小 b0/attn1・最大 b27/attn2 chained 2.005e-06)。§5.2 の「FP32 経路の重みは往復しても消える」見積りに対応する量。
- 非有限: `block_sim.json` の `nonfinite` 56 か所すべて 0。
- [3] golden manifest 照合 (`block_sim.txt` l.55): status ok・共通 68 キー・mismatch []。
  [3b] b25 attn1 logit (fp32 sim) max 216.1411・min −14.3237 = P1 オフライン値と一致 (l.56・json `logit_check_b25_attn1` state match)。
- **P5 slim golden** (`slim_manifest/manifest.json`): `status` **VALID**・verdict_overall PASS・p4_verdict PASS・smoke false・partial false・head `c547487…`・block0 / 15 / 25 / 27 各 56 tensor。
  置き場は研究機 `models/anima/golden_a2_slim` (gitignore 下・本体は未回収)。**容量 5.32GiB は実行者報告** (manifest にもログにも容量の記載は無い)。計画の見積り ~2.8GB より大きい。
- GPU_BUSY.txt: CPU のみの走行。ラッパに GPU_BUSY の扱いは無い。

**A2-P の完了判断** (record-writer・2026-10-30)
- 順序 (計画表下の「順序」): ① 波 1 = 済 (R-b0 / R-b0b) / ② R-a = 済 / ③ 波 2 = 済 (`0fda0b2`・`6848b21`・`c547487`) / ④ R-b = 済 (R-b①: meson build + 全テスト 66/66・K5 実重み件数・K6 golden 突合 / R-b②: P3〜P5) /
  ⑤ P6 = 済 / ⑥ 記録 = 本記録。
- 各小段の合格条件: P1 恒等式 PASS・P2 685/685・P3 ① ② PASS・P4 止める条件に当たらず・P5 VALID・P6 は step を特定 (uncond 標本の扱いは未決・下)・K1〜K4 / K6 test OK (R-b0b・R-b①)・K5 件数一致・K6 golden 2.08616e-06 ≤ 1e-5。
  K7 は「任意・情報のみ」で未実施。止める条件 (方式変更・重み方式) には当たっていない。P6 の新 golden 追加の決裁条件は、字義どおりの読みでは当たらないとメインセッションが解釈したが、
  最大が A2-2 の標本外 (step0 uncond) にあるため、標本に含めるかは**ユーザー決裁で未決** (「P6」の「標本との関係」)。
- 枝出力 FP16 / FP32 の決定が残る点: 決裁点は「最終決定はユーザー」で、2026-10-30 決裁で準備段の役割は**数値の提示まで**になった。準備段の成果物 (比較表 [4b] と事実ラベル) は揃っているので、
  決定が未決であることは A2-P の作業の完了を妨げないと判断した (record-writer の判断)。ただし A2-2 は枝出力の方式に依存するため、**A2-2 着手前にユーザー決定が要る** (record-writer の判断・A2-2 ハーネス設計案の提示とあわせて判断を求める想定)。P6 の uncond 標本の扱いも同様に A2-2 の標本設計に関わる未決事項。
  → 2026-10-30 ユーザー決裁で 2 件とも決まった (枝出力 = 設定で切替・既定 FP32 / uncond = A2-2 の標本に含める・「決裁点」の 2 つ目の注記)。上の「未決」「着手前にユーザー決定が要る」は当時の記録。
- 手順上の差 (記録として残す):
  - P6 は計画の ⑤ より前、さらに ③ 波 2 の完了前に走った: P6 開始 2026-10-30T21:18:44 (`p6_first.log` l.3) は `6848b21` (21:49:58) と `c547487` (22:01:43) の commit より前 (commit 時刻は `git show`)。P6 は `0fda0b2` (21:17:59) と P1 の結果だけに依存する。
  - 波 2 の K5 は `src/infer/anima_weights.cpp` を開発機で未コンパイルのまま commit した (`6848b21` 本文「anima_weights は未コンパイル (研究機 R-b① で初ビルド)」)。波 1 と同じく台帳の手順「test 緑 → レビュー → commit」と順序が違う。ビルドと test の緑は R-b① で確認。
  ④ の「GPU_BUSY で」は、R-b① と P6 のハーネスに GPU_BUSY.txt の扱いが無く、ログから確認できない。

**この時点で未実施・未決のもの** (順序 ③ 以降): P3 / P4 / P5・K5・R-b (R-b0 / R-b0b は途中確認のみ)・**P6 の実行**・P6 の新 golden 追加の決裁・枝出力 FP16 / FP32 の決定・A2-2 ハーネス設計案の提示。
→ 2026-10-30 更新: P3 / P4 / P5・K5・R-b・P6 は済 (上)。**残る決裁 (ユーザー) = 枝出力 FP16 / FP32 の決定・P6 で特定した step0 uncond を A2-2 の標本に含めるか** (後者は「決裁条件に字義どおりには当たらない」というメインセッションの解釈では閉じない)・残る作業 = **A2-2 ハーネス設計案の提示**。
→ 2026-10-30 更新 (2 つ目): 残る決裁 2 件はどちらもユーザー決裁で決まり、A2-2 ハーネス設計案も同日ユーザー承認 (依頼者申告・「決裁点」の 2 つ目の注記)。A2-P に残る決裁・作業は無い。次 = A2-2 の実装 (U0 / U1: スクリプト改修 → 研究機で uncond 標本を作る・H1: C++ block とハーネス・H2: 研究機で実走)。
任意の K7 は未実施。

### 5.4 A2-2 結果 (U1・H1b・H2 = 研究機 2026-10-30〜31) と診断段 (2026-11-06 決裁)

> **状態 (2026-11-06)**: H2 で parity **32 組すべて FAIL** (ゲート A・M は全 32 組で PASS (FAIL・HOLD 0 件)・B1 は HOLD 2 組・他の 30 組は PASS・B2 FAIL 5 組・R 全組 FAIL)。計画の停止規則で止めた。
> 2026-11-06 のユーザー決裁 D1〜D4 (依頼者申告・下) でゲート R と B2 を**置換**し、**A2-2 診断段** (S1〜S4) を行う。**A2-2 は未完了・原因は未切り分け**。
> ログ: `docs/logs/anima-a2/a22/u1/` (研究機 HEAD `7d1d53d`)・`docs/logs/anima-a2/a22/h2/` (研究機 HEAD `9787718`)・回収 commit `5ad9057`。
> 全 18 本の `*.log` で冒頭の HEAD と末尾の `HEAD after ... porcelain: []` が一致 (走行前後で HEAD 不変・作業ツリー clean・record-writer が全ファイルで確認)。以下の l. は `*.log.stdout` の行番号。

**実装 (開発機)**: U0 = `7d1d53d` (golden ダンプの `--capture-phase {cond,uncond}`・`--check-uncond`・block_sim / ruler の uncond 対応・massive 添字の全件保存・N_floor)。
H1 = `9787718` (`src/infer/anima_block.{hpp,cpp}`・`anima_block_config.hpp` (env `DOLLAMA_ANIMA_BRANCH_OUT`・既定 F32)・`src/tests/test_anima_block_parity.cpp`・`anima_parity_common.hpp`)。
H1 の CUDA 部は開発機で未コンパイルのまま commit し (`9787718` 本文)、研究機 H1b で初ビルドした (`h2/status.txt` l.1 = exit 0)。台帳の手順「test 緑 → レビュー → commit」と順序が違う点は波 1・K5 と同じ。

**U1 (uncond 標本・研究機 HEAD `7d1d53d`)**
- 既定 cond の再ダンプ vs `golden_a2`: 670 / 670 tensor **BIT-EXACT** (`u1/s0_compare.log.stdout` l.1-3)。
- uncond ダンプ (`golden_a2u`): GATES ALL PASS (`u1/s1_uncond_dump.log.stdout` l.56)・`--check-uncond` (a)〜(d) ALL PASS (`u1/s1_check_uncond.log.stdout` l.17)・
  block 内部 (`^dit_b[0-9]+_` 等) を除いた共通 222 キーが `golden_a2` と BIT-EXACT (`u1/s1_compare_common.log.stdout` l.1-4)。
- ruler cond の作り直し: 旧 `ruler.json` と添字以外の差 0 件 (`u1/s2_ruler_cond.log.stdout` l.211)。3 回目で成功した: 1 回目 exit 1 (引数のパス区切りだけの差)・2 回目 exit 2 (`--overwrite` の付け忘れで no-op) (`u1/status.txt` l.7-12・研究機実行者の注記)。
- ruler uncond: block25 attn1 logit 最大 **216.7464 at (13, 624, 2432)** (`u1/s2_ruler_uncond.log.stdout` l.206)。位置は P6 の step0 uncond (`prep/p6/p6_first/anima_logit_per_step.json` の rows・step 0 uncond = 216.74655 at [0, 13, 624, 2432]) と一致。
  同ログの見出し「step0 cond」(ログ l.205) と判定文「step0 cond で一致 … (P6 不要)」(ログ l.207) は capture phase を見ない固定の文言で、uncond 走行でもそのまま出る (出力元はスクリプト側の `git show 7d1d53d:scripts/dollma_anima_a2_ruler.py` l.410 / l.462)。
- uncond 模擬: 判定 PASS (`u1/s3_sim_uncond.log.stdout` l.5・l.61 = 両方式とも全枝 PASS)・事前 pytest 85 passed (`u1/s3_pytest.log.stdout` l.12)。
- N_floor: cond max 2.119e-03 / nfloor_delta 4.866e-04・uncond max 1.967e-03 / nfloor_delta 4.955e-04 (`u1/s4_nfloor_{cond,uncond}.log.stdout` l.1)。

**H1b / H2 (研究機 HEAD `9787718`・2026-10-31)**
- meson test 全体 68 本: OK 66 / FAIL 1 (`anima_block_parity`) / TIMEOUT 1 (`scheduler` 30.24s) (`h2/h2_meson_all.log.stdout` l.125-130)。scheduler の TIMEOUT は本記録では調べていない。
- 異常系: env 7 本のうち 1 本だけ設定 → 32 組とも `FAIL:not_run` (`h2/h2_abn1_weights_only.log.stdout` l.40)・全未設定 → SKIP・exit 0 (`h2/h2_abn2_no_env.log.stdout` l.7)。ヘッダコメントの仕様どおり (`git show 9787718:src/tests/test_anima_block_parity.cpp` l.18-19)。
- parity 単独 (`h2/h2_parity_single.log.stdout` l.16-48): `SUMMARY combos=32 pass=0 hold=0 fail=32` (l.48)・119.54s (l.50)。組 = block {0,15,25,27} × cond/uncond × chained/iso × f32out/f16out。

| ゲート (閾値は `anima_parity_common.hpp` l.41-47 @`9787718`) | 結果 |
|---|---|
| A (対 golden ≤ P1 物差し) / M (変調) | **全 32 組で PASS** (FAIL・HOLD 0 件 = ログに `FAIL:A` / `FAIL:M` / `HOLD:A` / `HOLD:M` が 0 件) |
| B1 (対模擬 ≤ max(0.25×模擬誤差, 4×N_floor)・HOLD 帯あり) | **HOLD 2 組** = b0 uncond iso f32out (l.33: attn2 1.409e-04 > 上限 1.018e-04・ff 2.442e-05 > 2.351e-05) / b0 uncond iso f16out (l.35: attn2 2.362e-04 > 1.996e-04・ff 1.188e-04 > 1.174e-04)。他の 30 組は B1 PASS (FAIL・HOLD 0 件) |
| B2 (配線の識別: rel(C++, 同方式) < 0.5 × rel(C++, 他方式)) | **FAIL 5 組 (7 枝)** = b0 cond iso f16out の attn2・ff (l.19) / b27 cond iso f16out の ff (l.31) / b0 uncond iso f32out の attn2 (l.33) / b0 uncond iso f16out の attn2・ff (l.35) / b27 uncond iso f16out の ff (l.47)。same / other の比は 0.565〜0.947 (record-writer がログの値から計算) |
| R (attn1 の RoPE 後 q / k を模擬と FP16 ビット比較: 不一致 ≤2%・最大 ≤2 ulp) | **32 組すべて FAIL**。不一致率 **8.713e-03〜2.244e-02**・最大 **507〜7719 ulp** |

- R は attn1 の q / k だけを見る (test l.63・l.380-393 @`9787718`) ので、chained / iso・f32out / f16out に依存せず、block × phase の 8 測定がそれぞれ 4 回表示されている (ログ上の値は 7 種類で、b0 は cond と uncond が同値)。
  8 測定とも最大 ulp で閾値を超える。不一致率 2% 超は b15 (cond / uncond の q・k) と b27 の k (cond 2.205e-02・uncond 2.244e-02)。b0 は不一致率 0.87〜0.91% だが最大 507 / 641 ulp。
- **停止**: 計画 (`~/.claude/plans/linear-wibbling-giraffe.md` l.105・版管理外) の停止規則「A / M / B1 / B2 / R の FAIL と HOLD … 直さずに止めて報告する。閾値は緩めない」に当たり、修正せず止めた。原因の切り分けは未実施 (`5ad9057` 本文)。

**2026-11-06 レビュー (Fable・要旨・依頼者申告・レビュー本文は repo 外)**。以下はすべて**疑い・未検証**:
- R: RoPE 前 q / k の GEMM の累積順の差 (模擬 = PyTorch CPU の sgemm / C++ = cuBLAS) で 1 FP16 ulp の差が生じ、RoPE の回転で項が打ち消し合う要素で ulp 単位の差が増幅される疑い。そうなら「最大 2 ulp」の基準は**前提が成り立っていない**疑い。
- B2: 比の形の判定 (同方式 < 0.5 × 他方式) は、方式差が小さい枝では構造的に配線を識別できない疑い。
- 見落としの仮説: cuBLAS の `CUBLAS_DEFAULT_MATH` が FP16 GEMM で reduced-precision reduction を許している可能性。
- 前提の現物 (record-writer が確認): C++ の q / k / v は `launch_gemm_fp16` (`src/infer/anima_block.cpp` l.308-310 @`9787718`) → 既定は cuBLAS GemmEx (`src/kernels/gemm.cu` l.529-534・形状条件 `use_cublas` 経由)・
  ハンドルは `CUBLAS_DEFAULT_MATH` で作る (同 l.373)。模擬は `torch.matmul` (`git show 7d1d53d:scripts/dollma_anima_block_sim.py` l.266) で device 指定がない (CPU)。reduced-precision reduction が実際に効いているかは**未確認**。

**2026-11-06 ユーザー決裁 D1〜D4** (ユーザー本人の発言・メインセッション経由の依頼者申告・一次記録は repo 外)
- **D1 (ゲート R の置換)**: R を「不一致率 2%・最大 2 ulp」から、**ペアノルム基準 r** と**対 golden rel_l2 物差し**へ置き換える。
  r = |y_cpp − y_sim| / (√2·ulp16(pair_norm) + ulp16(|y_sim|))。事前に固定する判定: **max r ≤ 2 かつ r > 1 の割合 ≤ 1e-5 → 前提側** / **r > 4 が 1 件でも → 実装側**。不一致率は表示のみにする。
  対 golden 物差しの閾値と偏りの数値基準は、決裁本文では定めていない (**未決**)。
  pair_norm = RoPE の回転の対 (d と d+64) にある y_sim の 2 要素のノルム (PL の具体化・S1 実装の定義)。中間帯 (前提側でも実装側でもない) の扱いは決裁に無い。
- D1 に対する補足 (決裁本文ではない・出典を分ける):
  - メインセッションの運用方針 (依頼者申告): 対 golden 物差しの閾値は値を見てからユーザー決裁に諮る。ulp16 の細部 (2^-14 未満と 0 は 2^-24) は S4 でユーザーに確認する予定。
  - メインからの追加指示 (依頼者申告): 偏りの数値基準は **S3 の前にユーザー決裁**を得る。PL 案 = r > 1 の件数の 50% 超が 1 群に集中し、かつその群の要素比率の 4 倍以上。
  - PL の具体化: ulp16 の細部 (上記) は PL が補った定義。中間帯は S1 で MID (= HOLD 扱い) にしている (作業ツリーの未 commit の S1 実装 `src/tests/anima_parity_common.hpp` l.385-387・l.516-519 で確認・commit 前のため行番号は変わり得る)。
- **D2 (ゲート B2 の置換)**: B2 を C++ の自己整合に置き換える = round16(y_f32out) と y_f16out の差が最大 ≤1 ulp・f16out の全要素が FP16 で表現可能。「同じ iso 入力で比べる」は PL の具体化 (依頼者申告)。
- **D3 (診断の範囲)**: 診断は test 側で行い、ライブラリ (`src/infer`・`src/kernels`) は変えない。reduced-precision reduction の切り分けは必須。fast_math の A/B はやらない。「test 側の指標・ダンプの追加だけで」という手段の具体化は PL による (依頼者申告)。
- **D4**: B1 HOLD (b0 uncond iso の attn2 / ff) の段分解は、模擬の中間量を出し直す必要があるので別段に切る (**未解消**)。
- 旧 R・旧 B2 は**閾値を緩めたのではなく置換**で、旧値 (不一致率・最大 ulp・比) は表示に降格する。**A・M・B1 の閾値は変えない**。

**次の段 = A2-2 診断段**: S1 test 側の改修 (開発機・実装中) → S2 別主体レビュー → (偏りの数値基準のユーザー決裁 = S3 の前・メインからの追加指示) → S3 研究機で 1 走行 → S4 判読してユーザーへ案を出す。


## 6. 構造の確定値 (diffusers 0.38.0 現物照合・A2-2 の golden 突合で最終確認)

> 出典: 研究機 anima 実行環境の diffusers **0.38.0** `models/transformers/transformer_cosmos.py`・`attention_processor.py`・
> `diffusers-anima-src` の `modeling_anima_transformer.py`・`sampling.py`・`constants.py` を 2026-10-23 に SSH で現物照合 (record-writer)。
> 計画は「diffusers main で Fable が確認」と書くが、**main と 0.38.0 の差分は照合していない**。A2-2 の golden 突合が最終確認になる。
> この照合はログ・ファイルとして repo に残していない (照合した参照ソースは研究機の環境内にあり、本書の記述が唯一の記録)。

- LayerNorm (norm1/2/3・norm_out): **eps 1e-6・affine なし**。分散は 2 パス or Welford で計算する
  (外れ値 2.7e5 で 1 パスの E[x²]−E[x]² は桁落ちする。既存 `src/kernels/layernorm.cu` は 1 パス)。
- AdaLN-LoRA: `e = linear_2(linear_1(SiLU(embedded_timestep))) + temb` (temb 6144 全体を加算・linear は bias なし)・
  chunk 順 shift / scale / gate・`x·(1+scale)+shift`。norm_out は 2 chunk で `temb[..., :4096]` を加算。
- time_embed: `Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0)` (既存カーネルと同規約)・temb = linear_2(SiLU(linear_1)) bias なし
  (出力 3×2048 = 6144)・embedded_timestep = RMSNorm(2048, eps 1e-6, weight) を timesteps_proj に掛けたもの。
- block 内の順序: `x += gate⊙attn1(n1(x))` → `x += gate⊙attn2(n2(x), ctx)` → `x += gate⊙ff(n3(x))`。to_q/k/v/out と FF は全て bias なし。
- qk RMSNorm は head 単位 128・**eps 1e-5** (diffusers `Attention` の既定)。他の RMSNorm は 1e-6。
- RoPE (DiT): **qk-norm の後・attn1 のみ** (attn2 には渡されない)。分割 t44 / h42 / w42 = 128、rotate_half は d↔d+64 ペア。
  rope_scale (1,4,4) は **NTK θ スケール** (θ_h = θ_w = 1e4·4^(42/40) ≈ 4.29e4・θ_t = 1e4)。T=1 なので t 成分は恒等。
  golden `dit_rope_cos/sin` と表を突合する。learnable pos embed は使わない (`extra_pos_embed_type=None`)。
- adapter: RMSNorm (1024 幅の pre-norm ×3 + out_proj 後の最終・qk-norm は head 64 幅・eps 1e-6)・RoPE θ=1e4・d↔d+32・
  **self と cross の両方に RoPE** (q = target 位置・k = Qwen 側の位置)。MLP・out_proj は bias あり。GELU は DiT・adapter とも **erf**
  (diffusers `GELU` 既定 `approximate="none"`・adapter は `nn.GELU()`)。出力に T5 weights を乗算し 512 長へ zero pad。
- cross-attn ctx は 512 全長で mask なし (zero pad 行も softmax 分母に寄与)。`rms_norm_rows` は全零行で 0 を返すこと (NaN 不可)。
- patch_embed (68→2048)・proj_out (2048→64) は bias なし。入力 17ch 目 (padding mask) は既定で全零。
  unpatchify は `permute(0,7,1,6,2,4,3,5)` (patch の逆順ではない・diffusers のコメントにも明記)。

## 7. A3 以降の落とし穴

- 既存資産は FP16 のみ: `DeviceWeights` は F16 以外で throw (`src/infer/unet.cu` の「is not FP16」)。BF16 重みは変換ロードが要る。
- split/merge heads は `src/infer/unet.cu` 内の static。流用するなら kernels へ移すか複製し、既存挙動を bit 不変に保つ。
- golden の比較量: 中盤 block の出力は残差が支配し corr がほぼ無条件に 1 になる → **delta と枝ごとの gate⊙y で比べる** (A2-2 と同じ)。
- golden 条件 (Euler・seed 1234・FP32) は E-4 の Anima 画像 (er_sde・seed 1000-1003・bf16) と比較できない。
- A0 の時間・VRAM は FP32・hook 付きの値で、自作実装の目標・分母に使わない。
- tokenizer: T5 は改行入り prompt で OV と不一致 (ゲート外)・空 prompt は C++ 側の特殊処理が要る・L 超過時の扱い (失敗させる or CPU/GPU 版へ退避) は未決 (A5)。
  (2026-10-30 追記: 空 prompt の置換 (pad 1 個・mask=1) と L 超過の拒否 (n ≥ L で `length_error`) は `0c97dc5` で C++ に実装済み (`c33ce9b` で純関数 `qwen_tokens_from_ov` へ切り出し・HEAD `c33ce9b` の現物で確認)。改行の扱い・拒否のままでよいか・退避先は未決のまま = §4.4「残件」。)
- ライセンス: A5 (backend 結線) 時に `THIRD_PARTY_NOTICES.md` で Anima を §1 へ移し、NVIDIA OML の "Built on NVIDIA Cosmos" 表示要否を判定する。
  また同ファイル「非商用ライセンスについて (Anima)」節のとおり、**A5 で HTTP 結線した後に第三者へ提供する構成は CircleStone §1.c の除外 (b)
  (第三者エンドユーザーと直接対話する・影響を与える利用) に当たり得る**。
  Qwen3 0.6B TE / Qwen-Image VAE / `hdae/diffusers-anima` のライセンスは**未取得** (同ファイル「未確認事項」節)。
  ライセンス判断はユーザー決裁 (CLAUDE.md ルール 3 ④)。
- 研究機は実走のみ・commit しない (成果物は scp → 開発機で commit)。GPU 実走は `GPU_BUSY.txt` で排他。`.cu` の文字列リテラルは ASCII。

## 8. 改訂履歴

- 2026-10-27 (研究機実走後・record-writer): A2-0 / A0' / A2-1 の研究機実走 (R0〜R3・HEAD `7c9462e`) の結果を §5.1 の結果欄と表下の補足に記載
  (数値は `docs/logs/anima-a2/` の現物から転記)。§3.4 に A0' `--extra-hooks` で埋まった未測定段の表を追加 (結論は「見込み」のまま)。
  §2 の A2 行と段一覧の日付・冒頭のログ所在を更新。A2-0 の期待「0 化 0 件」は未充足 (cast 0 = 7,945) と明記し、方式判断をユーザー判断事項として残した。
  A2-1 のベンチ値は条件 (warmup 3 / N=20)・exe 単体と meson 並列の差・DRAM 公称帯域超えを併記し、性能値として扱わない注記を付けた。A2-2 は未着手。
  同日 record-auditor 指摘 (条件付き PASS) の是正: L2 仮説の反例・「単独」の表記・a2_b 遅延の候補・A2-2 着手確認の理由と方式判断との区別・
  0 化寄与が A2-2 単独では分離できない旨・verdict の範囲外の向き・a2/a2_b のファイル sha256 差・A0' pytest を追記。
  同日 A2 独立レビューの反映: §5.2 を新設 (確認 / 推測 / 算術を区別)。§5.1 の b0 rel_l2「未調査」・A2-0 の「0 化 0 件」期待・A2-2 着手待ちの理由・
  meson OK 60 の SKIP 2 本・golden のファイル sha256 の扱いを §5.2 と整合させた。
- 2026-10-27 (再監査の是正・record-writer): §5.3「A2-P 準備段 (2026-10-27 承認)」を新設 (計画ファイルから転記)。§5.2 の A2-0 読み直しを計画どおりの内訳
  (FP32 経路 1,847 / FP16 に残る 6,098) に直し、qk-norm を `_wf32` にする 2,246 / 5,699 はレビューの設計案として分けた。§5.2 の決定調の文・§5.1・§2・§5 の枝出力の記述を
  §5.3 と整合 (枝出力は P3 で推奨・最終決定はユーザー)。重大 1 を「レビューの見立て」とし、delta は health.py で測っていない旨を追記。「判明」→「指摘」。
- 2026-10-27 (3 回目監査の是正・record-writer): §5.3 P4 の往復集合を 3 通りに (計画原文の「2,246」を引用し、qk-norm 重み FP16 確定の経緯を注記)・P3 に qk-norm FP16 を明記・
  方針に計画「検証」節から脱落していた 2 点 (HEAD 一致 + `git status --porcelain` 空の報告・CPU 重実走の時間ずらし) を追加。
- 2026-10-30 (R-a 記録・record-writer): §5.3「結果」に A2-P R-a (P1・P2 の研究機実走・研究機 HEAD `ef510d9`・ログ `93ece21`) を記載
  (数値はすべて `docs/logs/anima-a2/prep/` から行番号付きで転記・peak RAM / 秒は 2 回目 `ram/ra.status` を採用・1 回目の peakRAM 4MB は無効と明記・
  2 系統の出力は `anima_name_map.json` の elapsed_sec 以外同一)。P1 = FP32 恒等式 4 block PASS・massive は b15 の 12/4096 のみ・b0 仮説は「残差が小さく露出」と整合するが
  「唯一」は不支持 (b27)・P6 は「要」と判定・**未実施**。P2 = 685/685 bf16 bit 一致 PASS・名前変換以外の処理なし。§5.3 冒頭の状態と §2 の A2 行を最小限更新。K 系の結果は記載しない (後段)。
  同日 record-auditor 指摘 (条件付き PASS・中 3 / 軽微 3) の是正: P2 接頭辞の向き (on-disk は全件 `net.`・`core` / `llm_adapter` は root ラベル) を是正・
  b0 仮説の読みを「delta の誤差が out に露出」までに限定 (delta に bf16 残差丸めが混在・in の絶対値は比の代理にならない b27 反例を明記)・
  P6「要」がオフライン計算の正しさを検証しない非対称判定である旨と P6 の 2 つの選択肢を追記・2 回目 `ra.status` の有効性も二次である旨と
  P2 秒 307s のキャッシュ疑いを注記・§5.1 / §5.2 の b0 仮説に §5.3 への参照を追記 (旧文は残す)・R-b0 (K1〜K4・K6 のビルド + meson test 62 中 61 OK / groupnorm 帯域ゲート FAIL・単独 OK) を記録
  (スコープ拡大は依頼者の許可による・R-b の完了ではない・K6 golden 突合は未確認)。
  同日追記: §2 の見出しと A2 行に R-b0 を 1 文追記・K6 golden 突合の別走 (`rb0/k6_golden_*.log`・2 本とも max|diff| 2.08616e-06・合格) を §5.3 R-b0 に記録し、§2 と「未実施・未決」一覧から「K6 golden 突合 未判定 / の確認」を外した。
  同日 再監査 (条件付き PASS・中 2 / 軽微 3) の是正: §5.3 冒頭の状態行を R-a・R-b0・K6 golden 別走を含む内容に更新・P6 の読み方を「step0 cond の in-graph 最大と
  216.1411 の一致を必須確認・不一致なら最大の所在によらずオフライン計算の誤り」に書き直し (旧「選択肢は 2 つ」は網羅でなかった)・rb0 の HEAD / porcelain 不記載の対象を
  62 本走行と groupnorm 単独のログに限定・groupnorm 帯域ゲート FAIL に A2-1 の並列 PASS (443.11 GB/s) を反証側として併記 (原因は未確定)・
  rb0 ログが本記録と同じ commit で入る前提で「未追跡 / 未 commit」の文言を外し、出典の書式を R-a (`93ece21`) と R-b0 (同一 commit) に分けた。
  `docs/logs/anima-a2/README.md` に `prep/` と `prep/rb0/` の節を追記。
  同日 R-b0b 記録: コードレビュー (`8b1f92c`) 指摘の是正 3 本 (`e839f7b`・`89aaa9f`・`c777281`) と研究機再実走 (`rb0b/`・HEAD `c777281`) を §5.3「結果」に R-b0b として記載。
  K2 の B=1 新旧 bit 一致が R-b0 時点では自己比較で未検証だったこと (R-b0 の旧記述は残し後日判明の注記を追加) と、凍結版との比較で検証済みになったことを明記。
  §2 見出し・A2 行・§5.3 状態行・結果冒頭行・出典の書式を最小限更新。R-b は未完了のまま。
  同日 record-auditor 指摘の是正: 凍結コピーの「差は名前空間行と static のみ / 差なし」を、ガード行 (`LNM_MAX_C`・早期 return・throw) と公開ラッパの省略・カーネル本体は一致・
  テストケースはガードに掛からない範囲、に訂正 (旧記述は片方向の行集合比較による誤り)。K2 のケースの C 範囲を ln_modulate / gated_residual_add で書き分けた。
- 2026-10-30 (A1 C++ グルー記録・record-writer): §4.4 を新設 (`d3dda60`・`0c97dc5`・`c33ce9b` と研究機実走 `docs/logs/anima-a1/glue/`・HEAD `c33ce9b` の結果を転記)。
  §2 の A1 行を ✅ 完了 (A5 へ送る残件あり) に更新し、旧記述は同じ行に残した。✅ の根拠 (計画の A1 の中身と検証条件・A5 申し送り項目は A1 の完了条件でない) は §4.4 末尾。
  §5.1〜§5.3 の「`tokenizers.dll` SKIP 2 本」は当時の記録として変えず、原因 (meson のパスずれ・`d3dda60` で修正) を §4.4 に書いた。
  同日 record-auditor 指摘 (条件付き PASS・中 3 / 軽微 3) の是正: §4.4 に閾値の射程 (A1 real(n=41) 1 ケース基準・golden 2 prompt のみ・A1 `export_meta.json` の n=128 / n=64 / n=1 の CPU 値) を追記・
  改行の扱いを S2a で決めずに A5 へ送った判断者 (メインセッション・ユーザー未決裁) を明記・パスずれ期間の「meson 全緑」への影響 (推論・未確認) を追記・
  §7 の tokenizer 行に実装済み分と §4.4 残件への参照を追記 (旧文は残した)・「括弧を解釈しない」の射程を diffusers_anima 版未記録の範囲に限定。
- 2026-10-30 (A2-P 波 2・P6・R-b①・R-b② 記録・record-writer): §5.3「結果」に波 2 の実装 (`0fda0b2`・`6848b21`・`c547487`)・P6 (`prep/p6/`・HEAD `0fda0b2`)・
  R-b① (`prep/rb1/`・HEAD `6848b21`)・R-b② (`prep/p3/`・HEAD `c547487`) と「A2-P の完了判断」を追加 (数値は各ログ・json から行番号付きで転記)。
  計画表の P3〜P6・K5 行に状態とユーザー決裁 (massive 群の判定追加・枝出力は数値提示のみ = 2026-10-30・依頼者申告) と P4 の止める条件の読み方 (開発機側の解釈) を追記・
  K5 の計画との差 (`.cpp/.hpp`・`t_embedding_norm` を FP32 側) を追記・「決裁点」に「推奨まで」を置き換える注記・§5.3 冒頭の状態を完了に・§2 見出しと A2 行を更新。
  旧記述 (「実装中」「R-b は未完了」「P6 は未実施」・未実施一覧) は当時の記録として残し、→ 注記で更新。同日追記: §5 本文と §5.2 重大 2 の「P3 で推奨を出し」に、決裁後の状態 (数値提示のみ・最終決定は未決) を → 注記で追加 (旧文は残した)。
  同日 record-auditor 指摘 (条件付き PASS・中 2 / 軽微 5) の是正: P6「新 golden 不要 / 当たらない」を、決裁条件の字義どおりの読みによるメインセッションの解釈と明記し、
  golden の block 内部捕捉が step0 cond のみ (dump スクリプト l.1372 / l.1384) で A2-2 の標本が最大 logit の入力 (step0 uncond) を含まないこと・uncond を標本に含めるかはユーザー決裁で未決であることを追記
  (§2・§5.2 重大 2・§5.3 冒頭・P6 行・決裁点・結果 P6・完了判断・未決一覧)・§2 A2 行の行内改行を解消・完了判断の手順上の差に K5 未コンパイル commit と P6 が ③ 完了前だったことを追記・
  golden running との差が参照定数の 4 桁丸め内である旨を注記・pytest.log l.1 の生成元を「未回収で不明」に。
- 2026-10-30 (枝出力・uncond 標本の決裁と A2-2 ハーネス設計案の承認の記録・record-writer): ユーザー決裁 2 件 (枝出力 = 設定で FP16 / FP32 切替・既定 FP32・A5 で見直し / step0 uncond を A2-2 の標本に含める = 新 golden `golden_a2u` を正典に追加) と
  A2-2 ハーネス設計案の承認 (いずれも依頼者申告) を §5.3「決裁点」に 2 つ目の注記として記載し、§2 見出しと A2 行・§5 の枝出力 GEMM 項と精度レバー・§5.2 重大 2・§5.3 冒頭・完了判断・未決一覧に → 注記を追加 (旧文は残した)。
  誤差比 (f16out / f32out) は依頼文の「attn1/ff で 3〜4 倍」が b15 attn1 (1.29) と b25 ff (1.29) に合わないため、`full/block_sim.txt` l.18-29 から計算した範囲で書いた。
  同日 record-auditor 指摘 (条件付き PASS・中 3 / 軽微 1) の是正: 「未実装」「実装はまだ無い」を HEAD `4e24cc7` (git 管理下) の範囲に限定 (並行作業の未 commit 変更が作業ツリーにあるため)・決裁 ① の「画質・速度を比べて既定を見直す」の出典 (メインセッションの提案とユーザーの承認・依頼者申告) を追記し §2 の文言を揃えた・次の作業の列挙を U0 / U1・H1・H2 に。
- 2026-11-06 (A2-2 結果と診断段の記録・record-writer): §5.4 を新設。U1 (`a22/u1/`・HEAD `7d1d53d`) と H1b / H2 (`a22/h2/`・HEAD `9787718`) の結果を各ログから行番号付きで転記
  (parity 32 組すべて FAIL・ゲート別の内訳・R の値域・停止規則での停止)。2026-11-06 のレビュー要旨 (疑い・未検証として) とユーザー決裁 D1〜D4 (依頼者申告) と次の段 (診断段 S1〜S4) を記載。
  §2 見出しと A2 行・§5.1 の A2-2 行に → 注記を追加 (旧文「A2-2 の実装は HEAD `4e24cc7` には無い」等は当時の記録として残した)。
  同日 record-auditor 指摘 (条件付き PASS・中 4 / 軽微 4) の是正: A・M・B1 の「FAIL / HOLD なし」を「PASS (FAIL・HOLD 0 件)」に明確化・決裁本文と、メインの運用方針 / 追加指示・PL の具体化の出典を分離・偏りの基準を S3 前のユーザー決裁と明記・ruler の行番号をログ側に・pair_norm と中間帯 (MID) を追記。中 4 (CLAUDE.md 計測表への行追加) はメインが CLAUDE.md:180-181 に直接追記した (record-writer は辞退)。

- 2026-10-27: A0' 行と A2-2 行の bf16 物差しを実装 (`scripts/dollma_dump_anima_golden.py` の `register_tf_bf16`・`validate_args`・`compare_common`) に合わせて是正。旧記述「bf16 実行版を同 capture で 1 本」は full-bf16 run (`--dtype bf16`) と読め、A2 判定に使うのは teacher-forcing (`--tf-bf16`) のほう。数値は未実走のため無し。

- 2026-10-23: record-auditor 指摘 (重大 1・中 3・軽微 5) の是正。A1 を「完了」から「変換・ベンチ完了 / グルー未着手」へ、A2 承認主体・A3 以降未承認を明記、git status の列挙を削除、ライセンス除外 (b) を追記、TE token0 の記述・変調経路 FP32 の機序を補正。
- 2026-10-23: 新設 (A2-3 前半・record-writer)。A0/A1 結果・A2 方式 (推奨)・構造確定値・落とし穴を記載。A2-0 / A0' / A2-1 / A2-2 の結果欄は未実施のため空欄。
