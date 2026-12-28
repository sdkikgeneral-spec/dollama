# 03: A2-2 (DiT block 試験) を閉じる

状態: 保留 (07 の後に再開。**判定の変更を含むのでユーザー決裁が要る**)
結果: `result/03-a2-2-close.md`

## 目的

A2-2 の試験は 32 組すべて FAIL のままだが、残っている FAIL の理由は判定 R' だけ。R' を合否から外し、RoPE の合否を単体検証 `[A22-ROPE]` に一本化して A2-2 を終え、A3 へ進む。

## 前提

最新の実走は `docs/logs/anima-a2/a22/diag/s3b_parity_single.log.stdout` (研究機・HEAD `40ac87e`)。

| 判定 | 見ているもの | 結果 |
|---|---|---|
| A / M | 正解データとの差 / 変調値 | 全 32 組 PASS |
| B2' | 枝出力 f32 / f16 の自己整合 | 全 PASS |
| ROPE | RoPE kernel 単体 (FP32 模擬 3 通りと bit 一致) | 16/16 PASS |
| R' | RoPE 後の q/k を Python 模擬と比較 | 全 FAIL |
| B1 | Python 模擬との差 | HOLD 2 組 (b0 uncond iso の f32out / f16out・attn2 と ff)・他は PASS |

- R' は「RoPE に入る前の q/k の差が 1 ulp 以下」を仮定した判定。回転が恒等な t 軸でも r>4 が出たので、差は RoPE より前にあり、仮定のほうが成り立っていない (`docs/logs/anima-a2/a22/diag/preregistration.md` 事後節)。
- B1 の HOLD 2 組も、正解データとの差 (判定 A) では上限の 1/6 以下で PASS している。
- `[A22-ROPE]` は RRR の前提が崩れると「未実施」と表示するだけで FAIL にならない (`src/tests/test_anima_block_parity.cpp:800`)。終了コードは `rrr_problem` 経由で 2 になるが、合否を担わせるなら FAIL にする必要がある。

## 決裁してほしいこと

1. R' を合否から外し表示のみにする。RoPE の合否は `[A22-ROPE]` が担う。
2. B1 の HOLD 2 組は**閾値を変えず HOLD のまま記録**し、分解調査 (D4 の別段) は行わない。05 が不合格になったときだけ、原因候補として戻る。

## やること

1. `src/tests/test_anima_block_parity.cpp`
   - R' の結果を `g.add` しない (表示行は残し「参考」と書く)。「C++ の q/k_roped が 4 組で bit 一致」「RoPE 表の関係」の FAIL は残す。
   - ROPE は block × phase ごとに q・k の 2 件が実施されて PASS のときだけ合格。未実施と RRR の例外は FAIL にする。
   - ヘッダコメントの判定の説明と終了コードの説明を合わせる。
2. 研究機で `test_anima_block_parity` を単独で 1 回走らせる (約 3 分)。`docs/logs/anima-a2/a22/diag/` の `envset.ps1` / `h2wrap.ps1` / `launch.ps1` を流用し、`GPU_BUSY.txt` の作成を `Test-Path` で確かめてから始める。
3. 記録: `docs/anima-plan.md` §2 と §5.4 (S3・S3b の結果と本決裁)、`docs/roadmap.md`、CLAUDE.md 計測表の A2-2 行。

## やらないこと

- `src/infer`・`src/kernels` の変更、閾値 (A / M / B1) の変更。
- r>4 が d%64 = 2, 3 に集中する件、|sin θ| 別の表、S2 再レビューの軽微 4 件の対応 (残件に書くだけ)。

## 合格条件

| 確認 | 条件 | 走る機械 |
|---|---|---|
| parity | `combos=32 pass=30 hold=2 fail=0 rrr_problem=0`・終了コード 2 | 研究機 |
| HOLD の中身 | b0 uncond iso の f32out / f16out の B1 だけ | 研究機 |
| ROPE | 16 件すべて実施・PASS | 研究機 |

終了コード 2 は meson では FAIL と表示される。既知の HOLD として記録し、緑に見せる細工はしない。

## 止まる条件

上の 2 組以外に HOLD または FAIL が出たら、直さず報告する。

