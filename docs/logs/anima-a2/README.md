# docs/logs/anima-a2 — Anima A2 研究機実走ログ (R0〜R3・2026-10-27)

台帳: `docs/anima-plan.md` §5.1 (結果欄と表下の補足)。`prep/` (準備段 A2-P・`rb0/`・`rb0b/`・`p6/`・`rb1/`・`p3/` を含む) は同 §5.3「結果」。`a22/` (A2-2) は同 §5.4。本ファイルはログの所在と意味だけを書く。

## 実走条件

- 機械: 研究機 `KIK-WIN-RTX58` (RTX 5080)・repo は研究機の `E:\Develop\Projects\dollama`
  (`a2-1/testlog.txt` 冒頭の環境変数 `COMPUTERNAME=KIK-WIN-RTX58`・ssh セッション (`SSH_CONNECTION` あり) からの実行)。
- コード: HEAD **`7c9462e`**・作業ツリー clean。研究機では commit していない。
  ★研究機で commit していないので、git の author からは実走機を判別できない。実走機はこのファイルで記録する。
  HEAD と clean は開発機セッションが ssh で確認した申告で、ログ本文に HEAD の記載は無い。
- 成果物は開発機へ回収した (`a2-0/`・`a0p/` の出力先は研究機 `E:\Develop\dollama-runs\anima-a2\` = summary / `gpu_r3.ps1` 内のパス・`testlog.txt` は研究機 `build\meson-logs\`)。golden 本体 `models/anima/golden_*/anima_io.safetensors` は回収していない (gitignore 下)。
- Python 環境 (A0' の meta `env`): torch 2.11.0+cu128 / diffusers 0.38.0 / transformers 5.0.0・`fp32_precision=ieee`。
- GPU 排他: R3 のハーネス `gpu_r3.ps1` が `GPU_BUSY.txt` を作成し、終了時に削除する。

## 走行と対応ファイル

R0〜R3 は依頼者 (開発機セッション) の採番で、実行順を示すとは限らない。ログにある時刻は R3 終了 2026-10-27T22:51:09 (`a0p/gpu.status`)・
`poll.txt` の記録時刻 22:51:49・R2 の meson test 開始 22:51:59 (`a2-1/testlog.txt` 冒頭) のみ。R2 のビルドと R3 が時間的に重なっていたかはログから判断できない。

| 走行 | 内容 | ディレクトリ / ファイル |
|---|---|---|
| R0 | diffusers 0.38.0 の block 呼び出し引数の照合 (`TF_ROPE_ARG_IDX = 4` の前提) | `r0.log` (**生出力ではなく転記**) |
| R1 | A2-0 重みレンジ検査 (`scripts/dollma_check_anima_weight_range.py`・`anima-base-v1.0.safetensors` のみ) | `a2-0/` |
| R2 | A2-1 ビルド + `meson test -C build` + 新規 6 test の単独実行 | `a2-1/` |
| R3 | A0' golden 再ダンプ 3 走 + 比較 3 本 (`scripts/dollma_dump_anima_golden.py`) | `a0p/` |

## ファイルの意味

### `a2-0/`
- `anima_weight_range_summary.txt`: 全体・種別別の件数表と verdict (**こちらを読む**)。
- `anima_weight_range.json`: tensor 別の全件数 (summary の元データ)。
- `a2-0_stdout.log`: 標準出力。進捗行の後に summary と同じ表が出るが、日本語部分が文字化けしている (summary.txt は正常)。
- pytest / `--selftest` のログはここに無い (研究機に pytest が無い・selftest は研究機の出力を未回収)。

### `a2-1/`
- `compile1.log`: 初回ビルド (`meson compile`) の出力。
- `test1.log`: `meson test -C build` (並列実行) のサマリ。61 本中 OK 60 / TIMEOUT 1 (`scheduler`)。
- `testlog.txt`: 同じ meson test の全出力 (研究機 `build/meson-logs/testlog.txt` の写し)。新規 test のベンチ値もここに出る (並列負荷下の値)。
- `test_scheduler_rerun.log`: `scheduler` の単独再実行 (OK 0.36s)。
- `run_<test>.log` (6 本): 新規 test exe 単体の実行の出力 (他の GPU 負荷の有無は記録なし) (ln_modulate / gated_residual_add / rms_norm_rows / rope_apply / dit_misc / gemm_f32out)。
  呼び出しコマンドはログに残っていない。
- ベンチは warmup 3 / N=20 の中央値で、exe 単体と meson 並列で値が大きく違う。一部は DRAM 公称帯域を超える。**性能値として引かない** (台帳 §5.1 の注記)。

### `a0p/`
- `gpu_r3.ps1`: R3 のハーネス。再ダンプ (`--determinism`) → 既存 golden と比較 → a2 → a2_b → 比較 2 本の順に実行し、
  各走の exit / 秒 / GPU used peak を `gpu.status` に書く。
- `redump.log` / `.err`・`meta_golden_redump.json`: 既定引数の再ダンプ (block0 のみ・同一プロセス 2 回の決定性確認付き)。
- `a2.log` / `.err`・`meta_golden_a2.json`: `--capture-blocks a2 --extra-hooks --tf-bf16` の 1 本目。
- `a2_b.log` / `.err`・`meta_golden_a2_b.json`: 同条件の別プロセス 2 本目 (プロセス跨ぎ決定性用)。
- `.err` 3 本の中身は optimum の重複配布の警告 1 行のみ。
- `cmp_redump_vs_golden.log` (166/166 BIT-EXACT)・`cmp_a2_vs_golden_common.log` (`--common`・共通 166 キー BIT-EXACT)・
  `cmp_a2_vs_a2b.log` (670/670 BIT-EXACT): **UTF-16 LE** (PowerShell のリダイレクト)。読むときは `iconv -f UTF-16 -t UTF-8` 等で変換する。
- `gpu.status`: 各走の exit・秒・`gpuUsedPeak_MiB` (nvidia-smi 3 秒ポーリング・GPU 全体の used)。
  **`peakRAM_MB=4` は無効** (計測対象が実際の Python プロセスでない)。
- `poll.txt`: 別ポーリングの最大値 1 行 (python WorkingSet 最大・空き物理メモリ最小・GPU 最大)。採取スクリプトは未回収で、開始時刻の記載も無い。
- `health.py` / `health.log` / `health.json`: 研究機で実行した tf-bf16 物差しの健全性確認 (block {0,15,25,27} の出力 FP32 vs tfbf16 の rel_l2・cos 等)。

### `prep/` (準備段 A2-P の R-a・回収 commit `93ece21`)
- R-a = P1 物差し (`scripts/dollma_anima_a2_ruler.py`)・P2 名前対応表 (`scripts/dollma_anima_name_map.py`) の研究機実走 (スクリプト `ef510d9`)。
  各 `*.log` 冒頭に `HEAD: ef510d9` と status 欄 (空)。CPU のみ・機械名・日付は `93ece21` 本文の記載で、ログには無い。
- `p1/`・`p2/`・`ra.status`: 1 回目。`ra.status` の **`peakRAM_MB=4` は無効** (`93ece21` 本文の説明では venv ランチャーの親プロセスを測った)。所要秒は P1 40s / P2 449s。
- `ram/`: 2 回目 (同じ内容の再走)。`ram/ra.status` の peak RAM (P1 2788MB / P2 12664MB) を台帳で採用 (有効性の根拠も `93ece21` 本文)。
  `p1/` 配下の 5 ファイルは 2 系統でバイト同一・`anima_name_map.json` は `elapsed_sec` だけが異なる。
- `p1/p1.log` (= 冒頭 3 行の HEAD 欄 + `p1.out`・`p1.out` と `ruler.txt` は同一): FP32 恒等式・massive token・tfbf16 vs FP32 の枝別指標・block25 logit の表。`ruler.json` は同じ値の機械可読版・
  `ruler_manifest.json` は使用キーの tensor 内容 sha256 (68 キー)。`p1.err` は空。
- `p2/p2.log` (= 冒頭 3 行の HEAD 欄 + `p2.out`): 規則被覆・bf16 bit 一致の集計。`anima_name_map.json` = Cosmos 名 → diffusers 名の対応表 (685 件・shape・dtype・bit_exact)。
  `p2.err` は optimum の重複配布の警告 1 行のみ。

### `prep/rb0/` (R-b の途中確認 R-b0・台帳 §5.3「結果」R-b0 と同じ commit で追加)
- K1〜K4・K6 (`8b1f92c`) を含む研究機ビルドと meson test。R-b の完了ではない。6 ファイル:
  - `compile.log`: ビルド (meson 再設定 + ninja) の出力 (exit code の記載なし)。
  - `meson_test.log`: meson test 62 本走行のサマリと FAIL の出力 (呼び出しコマンドはログに無い・並列実行は実行者報告)。62 本中 OK 61 / FAIL 1 (groupnorm の multi-block 帯域ゲート)。
  - `testlog.txt`: **groupnorm 単独再実行のほうの** testlog (meson が上書きするため 62 本走行の testlog は残っていない)。
  - `groupnorm_solo.log`: groupnorm 単独再実行のサマリ (1/1 OK)。
  - `k6_golden_golden_a2.log` / `k6_golden_golden.log`: `DOLLAMA_ANIMA_GOLDEN` を golden_a2 / golden に向けた `meson test anima_rope` の別走。
    冒頭 l.1-4 に HEAD (`93ece21`)・`porcelain: []`・golden パス・date・host (ラッパ出力)。
- 上の 4 ファイル (compile〜groupnorm_solo) には HEAD・porcelain の記載が無い (HEAD `93ece21`・clean は実行者報告)。
- 注: この時点の K2 の新旧 bit 比較テストは自己比較だった (`prep/rb0b/` で是正後に再実走・台帳 §5.3「結果」R-b0b)。

### `prep/rb0b/` (R-b0b = コードレビュー是正 `e839f7b`・`89aaa9f`・`c777281` 後の再実走・台帳 §5.3「結果」R-b0b と同じ commit で追加)
- ハーネス `run_rb0b.ps1` が順に実行: ビルド → meson test → `testlog.txt` 複写 → `test_ln_modulate.exe` / `test_gated_residual_add.exe` 単独 →
  `test_anima_rope.exe` を golden あり (`k6_ok`) / 存在しないパス (`k6_missing`) で単独。最後に `DONE` を書く。
  `Hdr` を通る 6 本 (compile・meson_test・solo × 2・k6 × 2・`run_rb0b.ps1` l.12-31) は冒頭 l.1-4 に `HEAD=` (`c777281`)・`porcelain=[]`・date・host (ハーネスの `Hdr` が git から書く)、末尾に exit code。
- `compile.log`: ビルド出力 + `compile exit=`。
- `meson_test.log`: meson test のサマリ (62/62 OK) + `meson test exit=`。
- `testlog.txt`: **62 本走行の** testlog (meson test 直後に複写。`prep/rb0/testlog.txt` と違い単独再実行のものではない)。
- `solo_ln_modulate.log` / `solo_gated_residual_add.log`: K2 の `frozen(7c9462e)` 凍結版との bit 比較を含む単独実行の全出力。
- `k6_ok.log` / `k6_missing.log`: K6 golden 突合の正常系 (golden = `models\anima\golden\anima_io.safetensors`) / 異常系 (存在しないパス → FAIL・exit 1)。
- `DONE`: ハーネス完走の印 (`done` 1 行)。
- 上の `testlog.txt` (meson が書いたログの複写) と `DONE` には HEAD・porcelain も exit code も無い (HEAD `c777281` は同じ走行の他 6 本の冒頭で確認できる)。

### `prep/p6/` (P6 = block25 attn1 logit の step 特定・研究機 GPU・台帳 §5.3「結果」P6 と同じ commit で追加)
- `p6run.ps1 <first|full>`: ハーネス。`scripts/dollma_dump_anima_golden.py --denoise <first|full> --logit-per-step --no-vae-check --device cuda` を実行し、
  冒頭 l.1-3 に `HEAD=` (`0fda0b2…`)・`porcelain=[]`・date・host、末尾に exit・秒と `peak_vram_used_MiB` (nvidia-smi 0.5 秒ポーリング・**GPU 全体の used**) を書く。GPU_BUSY.txt は扱わない。
- `p6_first.log` / `p6_first/`: 1 step のみ (2 行 = step0 cond / uncond)。`p6_full.log` / `p6_full/`: 30 step (60 行)。
- `p6_*/anima_logit_per_step.json`: step × cond/uncond ごとの max / min と位置・`check_step0_cond_vs_offline` (P1 オフライン値との照合)・`overall_max` / `overall_min`。step は 0 始まり。
  `p6_*/anima_golden_meta.json`: 同走の golden meta。golden 本体 `anima_io.safetensors` は研究機にあり回収していない (正典化もしていない)。

### `prep/rb1/` (R-b① = K5 + 全テスト・研究機 HEAD `6848b21`・台帳 §5.3「結果」R-b① と同じ commit で追加)
- `wrap_a.ps1`: meson 再設定 (`reconfigure.log`) → ビルド (`compile.log`) → `A_DONE`。
- `wrap_b.ps1`: `DOLLAMA_ANIMA_GOLDEN` (`models\anima\golden`)・`DOLLAMA_ANIMA_WEIGHTS` (`anima-base-v1.0.safetensors`) を設定して meson test 全体 (`meson_test_all.log`) →
  単独 5 本 `single_<test>.log` (anima_bf16 / anima_dit_names / anima_weights / anima_te / anima_rope) → 重みを存在しないパスにした異常系 2 本 `neg_<test>.log` (anima_bf16 / anima_weights) → `B_DONE`。GPU_BUSY.txt は扱わない。
- 各 `*.log` は冒頭 l.1-4 に `HEAD=6848b21`・`porcelain=[]`・date・host (ハーネスの `Hdr`)、末尾に exit (単独と全体は秒も)。`A_DONE` / `B_DONE` は `DONE` 1 行。
- meson の testlog.txt は回収していない (OK test の stdout は `meson_test_all.log` に出ない)。単独 `-v` の各ログには stdout が出るが、日本語部分は文字化けしている。

### `prep/p3/` (R-b② = P3〜P5 の模擬・研究機 HEAD `c547487`・CPU・台帳 §5.3「結果」R-b② と同じ commit で追加)
- `run_sim.ps1 <tag> <out-dir> [追加引数]`: ラッパ。`scripts/dollma_anima_block_sim.py` を golden_a2・実重み・P2 名前表・P1 `ruler.json` で実行し、`<tag>.log` に
  冒頭 l.1-4 (HEAD・porcelain・date・host・cmd)・stdout・stderr・末尾 (exit・秒・`peak_ws_GB` = python プロセスの PeakWorkingSet64 の最大・実行後の HEAD / porcelain) を書く。
- `pytest.log`: 事前 pytest の出力 (71 passed)。l.1 は見出し行 (HEAD・porcelain・日時・host・venv に pytest を pip で入れた旨) で、生成したハーネスは未回収のため生成元は不明。対象ファイル・環境変数はログに無い。
- `smoke.log` / `smoke/`: `--blocks 25 --modes fp32 --smoke` (exit 4 = INCOMPLETE・合否ではない)。破棄したとされる 1 回目のスモーク (実行者報告) のログは無い。
- `full.log` / `full/block_sim.txt`・`full/block_sim.json`: 本走 (`--export-slim models/anima/golden_a2_slim`・exit 0)。`block_sim.txt` は `full.log` の stdout と同内容。
- `slim_manifest/manifest.json`: P5 slim golden の manifest (status・判定・head・抜粋 tensor の sha256 等)。slim 本体は研究機 `models/anima/golden_a2_slim/` (gitignore 下) にあり回収していない。

### `a22/` (A2-2 = U1 と H1b / H2・回収 commit `5ad9057`・台帳 §5.4)
- `u1/` (研究機 HEAD `7d1d53d`): `runlog.ps1` ラッパが `<tag>.log` に冒頭 (HEAD・porcelain・date・host・cmd)・stdout・stderr・末尾 (exit・秒・peak・実行後の HEAD / porcelain) を書き、`<tag>.log.stdout` / `.stderr` も残す。
  `s0_*` = 既定 cond の再ダンプと golden_a2 比較・`s1_*` = uncond ダンプ / `--check-uncond` / 共通キー比較・`s2_*` = ruler (cond は `try1` / `try2` の失敗 2 回を含む)・`s3_*` = pytest と uncond 模擬・`s4_*` = N_floor。
  `ruler_{cond,uncond}/`・`sim_uncond/`・`nfloor_{cond,uncond}.json`・`slim_uncond_manifest.json` は成果物の写し。`status.txt` は各段の exit と運用者の注記。
- `h2/` (研究機 HEAD `9787718`): `h2wrap.ps1` ラッパ (同じ書式・GPU used は system-wide)。`h1b_compile` = ビルド・`h2_meson_all` = meson test 全体・`h2_parity_single` = parity 単独 `-v`・
  `h2_abn1_weights_only` / `h2_abn2_no_env` = env の異常系 2 本。`status.txt` は各走行の exit・秒・peak。
- `u1/`・`h2/` の各 `*.log` (計 18 本) は冒頭の HEAD と末尾の `HEAD after ... porcelain: []` が一致している。

## このディレクトリに無いもの

- 研究機 commit・`anima-aesthetic-v1.1` の A2-0 検査・A2-2 (parity ハーネス未実装・未着手)。 → 2026-11-06 追記: A2-2 のログは `a22/` に追加済み (上の節)。この行の「未実装・未着手」は当時の記録。
