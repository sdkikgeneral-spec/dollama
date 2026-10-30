# docs/logs/anima-a1/glue — Anima A1 C++ グルー 研究機実走ログ (2026-10-30)

台帳: `docs/anima-plan.md` §4.4。本ファイルはログの所在と意味だけを書く (数値の読みは台帳)。

## 実走条件

- 機械: 研究機 `KIK-WIN-RTX58`・repo は研究機の `E:\Develop\Projects\dollama`。研究機では commit していない。
- 各ログ冒頭の 4 行 (`HEAD=` / `porcelain=` / `date=` / `host=`) はラッパ (`wrap_s2*.ps1` の `Hdr`) が実行直前に書いたもの。
  全ログで HEAD `c33ce9b`・porcelain 空。`final_state.txt` は走行後の同じ確認。
- 研究機側の出力先は `E:\Develop\dollama-runs\anima-a1\glue\` (ラッパ内のパス)。ここへ回収した。
- `GPU_BUSY.txt` の作成・削除はラッパに含まれていない (立てたかはここからは分からない)。

## 走行と対応ファイル

| 走行 | ラッパ | 内容 | ログ |
|---|---|---|---|
| S2a | `wrap_s2a.ps1` | `dollma_s2a_tokenize_probe.py` (`models/anima/.venv` の python) で diffusers_anima の `tokenize_with_weights` と OV tokenizer IR を 5 入力で突合 + 空 prompt の小 golden 作成。末尾に PATH の py 3.14 の openvino / openvino_tokenizers 版 | `s2a_tokenize_probe.log`・`empty_te_hidden_f32.npy`・`empty_ids.json` |
| S2 | `wrap_s2.ps1` | reconfigure → compile → `meson test -C build --print-errorlogs` 全件 (`DOLLAMA_ANIMA_GOLDEN` 設定下) | `s2_reconfigure.log`・`s2_compile.log`・`s2_meson_test.log` |
| S2b | `wrap_s2b.ps1` | 単独 `-v` 実行: `anima_te`・`text_conditioner`・`txt2img`・`anima_te` (存在しない golden パス = 異常系) | `s2_test_anima_te_v.log`・`s2_test_text_conditioner_v.log`・`s2_test_txt2img_v_cp932_crash.log` (下記)・`s2_test_anima_te_missing_golden.log` |
| S2c | `wrap_s2c.ps1` | S2b の txt2img ログを `_cp932_crash` に改名し、`PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8` で txt2img を再実行 | `s2_test_txt2img_v.log` |

- `S2_DONE` / `S2B_DONE` / `S2C_DONE` は各ラッパの完了印 (中身は `DONE` のみ)。
- `wrap_s2.ps1` も単独 `-v` 実行 2 本を含むが、テスト名を `test_anima_te` と書いていた (meson のテスト名は `anima_te`)。
  同名のログは S2b で上書きされており、S2 版の中身は残っていない。現存する `s2_test_anima_te_v.log` / `s2_test_anima_te_missing_golden.log` は S2b のもの (冒頭 date で確認できる)。

## ファイルの意味

- `s2a_tokenize_probe.log`: 入力ごとに Python (PY) と OV の qwen / t5 id 列・weights の集合・`MATCH` 行。最後に `prepare_condition_inputs("")` (CUDA FP32) の hidden の shape と統計。
  冒頭の `SyntaxWarning` はスクリプトの `"\(x\)"` リテラルに対するもの (Python は `\(` をそのまま残すので、入力はバックスラッシュ入りの `\(x\)` = ログの repr `'\\(x\\)'`)。
- `dollma_s2a_tokenize_probe.py`: S2a のスクリプト本体 (研究機で実行した写し・repo の `scripts/` には入っていない)。
- `empty_te_hidden_f32.npy`: 空 prompt の TE 出力 `[1,1,1024]` f32。`empty_ids.json`: `qwen_ids` はスクリプト内の定数 `[151643]`・`t5_ids` は `prepare_condition_inputs` の出力。
  **正典ではなく、C++ test はどちらも使っていない**。
- `s2_reconfigure.log`: `Message: TOKENIZERS_DLL=...openvino_tokenizers.dll` の行で検出パス修正 (`d3dda60`) の効果が分かる。
- `s2_compile.log`: 変更分の再ビルド (`test_anima_te` ほか)。
- `s2_meson_test.log`: 全件 63 本の判定。OK の test の stdout は出ない (`--print-errorlogs`)。
- `s2_test_txt2img_v_cp932_crash.log`: **meson 自体**が test 出力を cp932 コンソールへ書く際に `UnicodeEncodeError` (U+2014) で落ちた記録 (exit 2・`Ok: 0 / Fail: 0`)。
  test の失敗ではない。棄却した走行として残す。
