# モデル調査 (2026-12-26)

プロジェクト開始後に出た LLM・画像生成モデルを洗い直し、何を変えるかをまとめる。出典は Web 調査で、特記がない数値は配布元または記事の申告値。**手元では測っていない。**

## 用途と優先順位 (2026-12-26 ユーザー)

用途は漫画。**狙ったポーズが指まで正確に出ることが最重要**で、使える言葉も増やす。色は二番手以降。

## 結論

1. **ポーズ制御の比較で画像モデルを選び直してから自作する。** 今の移植先 Anima base は、公式実装の FP32 出力 (`docs/logs/anima-a0/anima_golden_decode.png`) でも指の絡みが不自然で、カップが手に持たれず浮いている。1 枚の例だが、base を完璧に移植しても再現されるのはこの絵になる。
2. **LLM は NPU に置く小型モデルを第一候補にする。** 本命は LFM3-1.7B の 4bit 版 (約 1GB)。VRAM を使わない。
3. **ポーズは、骨格図や 3D 人形での指定を主役にする。** 言葉だけで関節の位置まで決めるのは難しい。自作済みの SDXL に ControlNet を足す案も、制御用の重みが揃っている点で有力な候補に入れる。
4. **言葉は語彙集と LLM の両方で増やす。** ポーズ・手の形・画角を中心に 400 語以上を用意し、そこに無い言い回しは LLM が受け止める。

次の作業は `src/prompts/01-image-model-bakeoff.md` と `02-words-llm.md`。

## 手元の画像で見えること

`docs/logs/e1/` (自作 SDXL) と `docs/logs/e4-anima/` (公式系実装の Anima) の縮小一覧を 2026-12-26 に目視した。各条件 4 枚で、解像度・余白・設定も揃っていないため、傾向の参考に留める。

| 題 | 自作 SDXL (Illustrious) | Anima aesthetic v1.1 |
|---|---|---|
| カップを両手で持つ | 4 枚中 1 枚に、画面外の別人の手が出る | 4 枚とも持てている |
| 女の子 2 人 | 4 枚中 1 枚で人数が大きく崩れる | 4 枚とも 2 人 |
| 走る全身 | 手足のつながりが怪しいものがある | 4 枚中 1 枚で体のねじれが破綻気味 |

Anima 系は改善するが、激しい動きは言葉だけでは足りない。

## 画像モデル

| モデル | 規模・step | 16GB で動くか | 特徴 | ライセンス |
|---|---|---|---|---|
| Illustrious / NoobAI (現行世代) | SDXL 2.6B・20〜30 | 可 | タグ中心。LoRA と ControlNet が豊富 | 版による |
| **Anima** aesthetic v1.1 / **turbo v1.2** (2026-12) | 2B・30〜50 / 8〜12 | 可 (第三者計測で約 7GB) | アニメ専用。タグと自然文の両方。有志のポーズ制御あり (LLLite) | 非商用 (出力は商用可) |
| **Qwen-Image-2.1 / Turbo** (2026-09) | 7B・40 / 8 | 量子化版なら可の見込み (Q4 で約 11GB) | **透過画像を直接生成**・参照画像 10 枚まで・ポーズ編集。文章の理解役は 8B | 非商用の研究用 |
| Krea 2 Turbo (2026-06) | 12B 級・8 | fp8 12.2GB / NVFP4 7.2GB + 文章の理解役 | 自然文と構図に強い。ポーズ用 LoRA は 23GB 使用の報告 | 独自 (年商 100 万ドル未満は商用可) |
| MOSS-Image (2026-10) | 5B・50 (有志の 4 step 版あり) | 未確認 | 文字とレイアウト向き | Apache-2.0 |
| Z-Image Turbo / FLUX.2 klein 4B | 6B・8 / 4B・4 | 可 | 汎用・高速。アニメ向けの蓄積は薄い | Apache-2.0 |

- 手の良し悪しを同条件で比べた信頼できる公開データは見つからなかった。Anima と Illustrious の比較は個人ブログで意見が割れている。だから手元で比べる。
- 動画モデルで一枚絵を作る方法は、アニメでの実績を確認できなかったので候補に入れない。

### 動画の進歩が一枚絵に効いている部分

Anima の本体は NVIDIA の世界モデル系 (Cosmos-Predict2) が土台で、VAE も動画用の構造を持つ。いまの一枚絵の主流は動画と同じ部品でできている: DiT・flow matching・LLM による文章理解・8 step 前後への蒸留。これまで作った部品 (attention・RMSNorm・RoPE・flow の計算) は、選び直しても多くが使い回せる。

速度への影響も大きい。Anima base は 30 step × CFG の 2 回 = 60 回の計算、turbo は 8 step × 1 回 = 8 回で済む。カーネルの高速化 (G-14k) より先に検討する価値がある。

## LLM

| モデル | 4bit の大きさ | 日本語 | NPU 用の配布 | ライセンス |
|---|---|---|---|---|
| **LFM3-1.7B** (2026-10) | 約 1.1GB | 明記あり | あり | LFM v1.0 (年商 1,000 万ドル未満は商用可) |
| Qwen3-4B | 約 2.5GB (概算) | 未確認 | あり | Apache-2.0 |
| MiniCPM5-2B (2026-09) | 1.56GB | 記載なし (英・中) | あり (精度不良の既知問題あり・channel-wise 版) | Apache-2.0 |
| Qwen3.5-4B (2026-02) | 2.74GB | 「201 言語」 | 見つからず | Apache-2.0 |
| Gemma 4 E2B | 3.11GB | 「35 以上の言語」 | 見つからず | Apache-2.0 |
| Ternary Bonsai 8B (2026-04) | 1.75GB (3 値) | 記載なし | 見つからず | Apache-2.0 |

- 4B 以下の総合順位 (Artificial Analysis・2026-12-07 時点の二次情報) は LFM3-1.7B が 2 位、MiniCPM5-2B が 3 位、Qwen3.5-2B が 7 位。
- **CLAUDE.md の「NPU は LLM 自己回帰に不適」は見直しが要る。** OpenVINO GenAI は固定形状で NPU の LLM を動かす (既定は入力 1,024 + 出力 128 token)。研究機での実測後に書き換える。
- Ternary Bonsai の登場で、3 値 LLM は小さな自作モデルで試す段階を過ぎた。自作 33M の 3 値化は優先度を下げてよい。
- 自作 33M タグ LM は語彙 4,999・タグ列のみで、ポーズや構図を文で伝えられない。比較の基準として残し、生成経路につなぐ対象 (M8) は小型 LLM に置き換える案とする。
- 16GB の GPU は研究機 (RTX 5080)。開発機は GTX 1080 Ti の 11GB。

## 進化に追従する決まり (案)

1. **自作する前に、既存の実行環境で品質を確かめる。** 目視の合格を得たモデルだけを C++/CUDA に移す。
2. **比較の題と採点ページを使い回す。** 新モデルは同じ 8 ポーズで比べ、今のモデルに勝ったら候補にする。
3. **3 か月に 1 回、この調査をやり直す。** 移植の途中でも、品質の差が明らかなら切替を提案する。
4. **モデル固有の部分と共通部品を分ける。** attention・正規化・位置表現・sampler は共通、block の構成と重みの名前は固有とする。

## 主な出典

- 画像: [Anima](https://huggingface.co/circlestone-labs/Anima) / [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) / [Qwen-Image-2.1 の VRAM とライセンス](https://ai.rs/ai-for-business/qwen-image-2-1-open-weights-licence-vram) / [Qwen Turbo の量子化版](https://alphasignal.ai/news/unsloth-shrinks-qwen-image-2-1-turbo-to-2-47-gb-for-consumer-gpus) / [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo) / [Krea 2 のポーズ LoRA](https://note.com/kongo_jun/n/nace8c41abb6b?hl=en) / [MOSS-Image](https://ai.miraheze.org/wiki/MOSS-Image) / [公開画像モデルの比較](https://thestudiodesk.com/blog/best-open-weight-image-generators) / [アニメ系の比較](https://insiderllm.com/guides/best-anime-stylized-checkpoints-local-image-generation/)
- 手とポーズ: [Anima の手の検証](https://note.com/stray_dog0012/n/n9d14432b3818?hl=en) / [Anima ポーズ制御 (toyxyz)](https://huggingface.co/toyxyz/Anima_ControlNet-LLLite) / [Anima-LLLite (kohya-ss)](https://huggingface.co/kohya-ss/Anima-LLLite)
- LLM: [小型 LLM の順位と大きさ](https://gpuwerk.com/blog/best-small-language-models/) / [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) / [LFM3 の NPU 版](https://huggingface.co/OpenVINO/LFM3-1.7B-int4-gq-ov) / [Qwen3-4B の NPU 版](https://huggingface.co/OpenVINO/Qwen3-4B-int4-gq-ov) / [Ternary Bonsai](https://prismml.com/news/ternary-bonsai)
- NPU: [OpenVINO GenAI の NPU 対応](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html) / [NPU 用 LLM の一覧](https://huggingface.co/collections/OpenVINO/llms-optimized-for-npu-686e7f0bf7bc184bd71f8ba0) / [NPU の速度報告](https://github.com/aweussom/NoLlama/blob/main/docs/BENCHMARKS.md)
