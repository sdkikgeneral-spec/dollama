# docs/logs/anima-a2 — Anima A2 研究機実走ログ (R0〜R3・2026-10-27)

台帳: `docs/anima-plan.md` §5.1 (結果欄と表下の補足)。本ファイルはログの所在と意味だけを書く。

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

## このディレクトリに無いもの

- 研究機 commit・`anima-aesthetic-v1.1` の A2-0 検査・A2-2 (parity ハーネス未実装・未着手)。
