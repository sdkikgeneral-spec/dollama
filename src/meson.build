deps     = []
cpp_args = []

if openvino_dep.found()
  deps     += openvino_dep
  cpp_args += '-DHAVE_OPENVINO'
endif

if cuda_dep.found()
  deps     += cuda_dep
  cpp_args += '-DHAVE_CUDA'
endif

# HTTP サーバー (cpp-httplib + nlohmann/json)。純 C++・CUDA/OpenVINO 非依存。
# exe / test_http にのみ追加する (推論テスト群には不要)。
http_deps     = []
http_cpp_args = []
if http_enabled
  http_deps     += http_dep
  http_cpp_args += '-DHAVE_HTTP'
  # cpp-httplib は Windows 10 以降の Win32 API を要求する。MinGW GCC は
  # _WIN32_WINNT を既定で低く設定するため、httplib.h の Windows 版判定 /
  # CreateFile2 が通るよう Windows 10 (0x0A00) を明示する (MSVC では既定で充足)。
  # なお非同期名前解決 (GetAddrInfoExCancel) は MinGW の msvcrt ヘッダに無いため、
  # サブプロジェクトオプション cpp-httplib:non_blocking_getaddrinfo=disabled で無効化する。
  if is_win
    http_cpp_args += '-D_WIN32_WINNT=0x0A00'
  endif
endif

# src/ をインクルードパスに追加 (core/*.hpp を #include "core/tensor.hpp" で参照可能)
src_inc = include_directories('.')

# .cu 用 CUDA 引数 (CUDA 有効時のみ参照)。
# - -DHAVE_CUDA: pipeline_generator.hpp 等のガードを開く。
# - /utf-8: 日本語コメント (UTF-8) を CP932 誤読させない (MSVC ホスト)。
# - /std:c++14: CUDA 13.3 + MSVC で c++17/20 ヘッダ組合せの 0xC0000409 を回避。
# - /arch:AVX2: S3-0。.cu のホスト部 (カーネル起動グルー等) にも AVX2 を効かせる。
#   -Xcompiler でホストコンパイラ (cl) にのみ転送 (device codegen には無影響)。
#   revert は -Dhost_avx2=false。
cuda_args = []
if cuda_enabled
  cuda_args = ['-DHAVE_CUDA']
  if cpp.get_id() == 'msvc'
    cuda_args += ['-Xcompiler', '/utf-8']
    cuda_args += ['-Xcompiler', '/std:c++14']
    if get_option('host_avx2')
      cuda_args += ['-Xcompiler', '/arch:AVX2']
    endif
  endif
endif

# DiffusionPipeline を構成する CUDA カーネル群 (test_diffusion と同一)。
# main 実行ファイルが PipelineGenerator (= DiffusionPipeline) をリンクするため必要。
diffusion_cu_sources = [
  'infer/diffusion.cu',
  'infer/unet.cu',
  'kernels/vae_decode.cu',
  'kernels/conv2d.cu',
  'kernels/device_arena.cu',  # G-8k S1b: conv2d im2col が bump アリーナを使う
  'kernels/groupnorm.cu',
  'kernels/layernorm.cu',
  'kernels/activation.cu',
  'kernels/geglu.cu',
  'kernels/attention.cu',
  'kernels/attention_fast.cu',  # FAST モード G-3k: unet.cu が launch_attention_fast を参照
  'kernels/gemm.cu',
  'kernels/elementwise.cu',
  'kernels/bias_add.cu',
  'kernels/timeembed.cu',
]

# ----------------------------------------------------------------
# dollama 実行ファイル (main)
# ----------------------------------------------------------------
# DI 設計 (ST-5):
#   main.cpp は CUDA 非依存の cpp TU。PipelineGenerator の構築は
#   make_pipeline_generator() ファクトリ越し。実装を CUDA 有無で切り替える:
#     - CUDA 有効: pipeline_generator_factory.cu + DiffusionPipeline 全 .cu をリンク。
#     - CUDA 無効: pipeline_generator_factory_stub.cpp (nullptr 返し) をリンク。
#   これにより CUDA 無効ビルドでも main がリンクでき、重み不在でも HTTP が起動する。
exe_sources = ['main.cpp']
exe_cuda_sources = []
if http_enabled
  exe_sources += 'server/api.cpp'
  # 拡散 backend プラグイン枠 (make_backend registry)。cli_generate.hpp が呼ぶ。
  # SDXLBackend の参照は OV 有無で本 .cpp 内でガードされる (OV 無なら sdxl は nullptr)。
  exe_sources += 'server/diffusion_backend.cpp'
  if cuda_enabled
    # CUDA 有効: 本 txt2img を DI 可能にする。factory.cu / diffusion_runner.cu と全カーネルをリンク。
    exe_cuda_sources += 'server/pipeline_generator_factory.cu'
    exe_cuda_sources += 'server/diffusion_runner.cu'
    exe_cuda_sources += diffusion_cu_sources
  else
    # CUDA 無効: ファクトリ / runner は nullptr を返す cpp スタブ。main は Stub にフォールバック。
    exe_sources += 'server/pipeline_generator_factory_stub.cpp'
    exe_sources += 'server/diffusion_runner_stub.cpp'
  endif
  # M-6: マッティング (IMatter) の make_matter 実体。cli_generate.hpp が呼ぶ。
  #   OV 有効 → OV 実体 (matter_runner.cpp)、OV 無効 → nullptr 返しの stub。
  if openvino_dep.found()
    exe_sources += 'server/matter_runner.cpp'
  else
    exe_sources += 'server/matter_runner_stub.cpp'
  endif
  # B-5-3: 品質スコアラ (IScorer) の make_scorer 実体。cli_generate.hpp が呼ぶ。
  #   OV 有効 → OV 実体 (scorer_runner.cpp)、OV 無効 → nullptr 返しの stub。
  if openvino_dep.found()
    exe_sources += 'server/scorer_runner.cpp'
  else
    exe_sources += 'server/scorer_runner_stub.cpp'
  endif
endif

exe = executable('dollama',
  sources             : files(exe_sources + exe_cuda_sources),
  include_directories : src_inc,
  dependencies        : deps + http_deps,
  cpp_args            : cpp_args + http_cpp_args,
  cuda_args           : cuda_args,
)

# SPSCQueue 単体テスト
test_queue_exe = executable('test_queue',
  sources             : files('tests/test_queue.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('spsc_queue', test_queue_exe)

# Tensor 単体テスト
test_tensor_exe = executable('test_tensor',
  sources             : files('tests/test_tensor.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('tensor', test_tensor_exe)

# Allocator 単体テスト
test_allocator_exe = executable('test_allocator',
  sources             : files('tests/test_allocator.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('allocator', test_allocator_exe)

# CLIP NPU 推論テスト
test_clip_exe = executable('test_clip',
  sources             : files('tests/test_clip.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('clip', test_clip_exe)

# TextConditioner (SDXL prompt -> UNet 入力埋め込み) テスト (Phase 2-6b Stage D)
# text_conditioner.hpp / clip_tokenizer.hpp / clip_encoder2.hpp は HAVE_OPENVINO ガード越し。
# golden / モデル / openvino_tokenizers.dll のパスを -D 埋め込み (cwd 非依存)。
# openvino_tokenizers.dll は python の openvino_tokenizers パッケージから自動検出する
# (見つからなければ空文字 → test 側で [SKIP])。
txt2img_golden    = meson.project_source_root() / 'src' / 'tests' / 'data' / 'txt2img_io.safetensors'
sdxl_tok_l_xml    = meson.project_source_root() / 'models' / 'sdxl-tokenizer-l' / 'openvino_tokenizer.xml'
sdxl_tok_g_xml    = meson.project_source_root() / 'models' / 'sdxl-tokenizer-g' / 'openvino_tokenizer.xml'
sdxl_enc_l_xml    = meson.project_source_root() / 'models' / 'sdxl-text-encoder-l' / 'model_ov.xml'
sdxl_enc_g_xml    = meson.project_source_root() / 'models' / 'sdxl-text-encoder-g' / 'model_ov.xml'

ov_tok_dll = ''
find_dll = run_command('python',
  meson.project_source_root() / 'scripts' / 'archives' / 'dollma_find_ov_tokenizers_dll.py',
  check : false)
if find_dll.returncode() == 0
  ov_tok_dll = find_dll.stdout().strip()
endif
message('TOKENIZERS_DLL=' + ov_tok_dll)

test_text_conditioner_exe = executable('test_text_conditioner',
  sources             : files('tests/test_text_conditioner.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + [
    '-DTXT2IMG_GOLDEN_PATH="' + txt2img_golden + '"',
    '-DTOKENIZER_L_XML="' + sdxl_tok_l_xml + '"',
    '-DTOKENIZER_G_XML="' + sdxl_tok_g_xml + '"',
    '-DENCODER_L_XML="' + sdxl_enc_l_xml + '"',
    '-DENCODER_G_XML="' + sdxl_enc_g_xml + '"',
    '-DTOKENIZERS_DLL="' + ov_tok_dll + '"',
  ],
)
# OV モデル 3 本ロード + NPU/CPU コンパイルで重い。既定 30s を超えうるため延伸。
test('text_conditioner', test_text_conditioner_exe, timeout : 180)

# Anima A1: Qwen3 TE グルー (anima_text_tokenizer.hpp / qwen3_encoder.hpp) のテスト。
# T1 純関数はどこでも緑。T2〜T5 は IR / tokenizers.dll / DOLLAMA_ANIMA_GOLDEN (A0 golden) が揃う研究機でのみ走り、
# 欠けていれば [SKIP] (exit 0)。DOLLAMA_ANIMA_GOLDEN が設定済みで読めなければ FAIL。パスは -D 埋め込み。
anima_te_xml     = meson.project_source_root() / 'models' / 'anima-text-encoder' / 'model_ov.xml'
anima_tok_qwen   = meson.project_source_root() / 'models' / 'anima-tokenizers' / 'qwen' / 'openvino_tokenizer.xml'
anima_tok_t5     = meson.project_source_root() / 'models' / 'anima-tokenizers' / 't5' / 'openvino_tokenizer.xml'
test_anima_te_exe = executable('test_anima_te',
  sources             : files('tests/test_anima_te.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + [
    '-DANIMA_TE_XML="' + anima_te_xml + '"',
    '-DANIMA_TOK_QWEN_XML="' + anima_tok_qwen + '"',
    '-DANIMA_TOK_T5_XML="' + anima_tok_t5 + '"',
    '-DTOKENIZERS_DLL="' + ov_tok_dll + '"',
  ],
)
# TE IR の NPU/CPU コンパイル + 計測 (N=20 x 2 デバイス) で既定 30s を超えうるため延伸。
test('anima_te', test_anima_te_exe, timeout : 180)

# WD14 CPU 推論テスト
test_wd14_exe = executable('test_wd14',
  sources             : files('tests/test_wd14.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
# OV モデルロードが重く既定 30s を超えうる (並列実行時の CPU 競合で顕著)。
test('wd14', test_wd14_exe, timeout : 120)

# Model B Stage 1: QualityGate (WD14 異常タグ soft ゲート) テスト
# quality_gate.hpp は OV 非依存 (WD14 スコアベクタを引数で受ける)。
# 合成 CSV + 合成スコアで実走するため OV ロード不要・常時緑 (timeout 延伸不要)。
test_quality_gate_exe = executable('test_quality_gate',
  sources             : files('tests/test_quality_gate.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('quality_gate', test_quality_gate_exe)

# Model B / B-3e: QualityScorer (ScorerNet 品質スコアラ) OV 推論グルー テスト
# quality_scorer.hpp は OV ガード越し (HAVE_OPENVINO 未定義時は推論 [SKIP]・logits_to_result は常時)。
# IR (model_ov_fp32.xml) は .gitignore 済・再生成可。golden は src/tests/data/scorer/。
# パスは meson の cpp_args で -D 埋め込み (cwd 非依存)。OV/IR/golden 不在は test 側で [SKIP]。
# glue 単体ゆえ外部 .cpp リンク不要 (matter_runner のような stub 切替も不要)。
scorer_model_xml   = meson.project_source_root() / 'models' / 'scorer-net' / 'model_ov_fp32.xml'
scorer_golden_path = meson.project_source_root() / 'src' / 'tests' / 'data' / 'scorer' / 'golden_scorernet.safetensors'
test_quality_scorer_exe = executable('test_quality_scorer',
  sources             : files('tests/test_quality_scorer.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + [
    '-DSCORER_MODEL_XML="' + scorer_model_xml + '"',
    '-DSCORER_GOLDEN_PATH="' + scorer_golden_path + '"',
  ],
)
test('quality_scorer', test_quality_scorer_exe)

# マッティング (ISNet-anime) CPU 推論テスト (M-4)
# matting.hpp は OV ガード越し (HAVE_OPENVINO 未定義時は推論 [SKIP]・compose_rgba は常時)。
# モデル (model_ov_fp32.xml) は .gitignore 済・再生成可。golden は src/tests/data/matting/。
# パスは meson の cpp_args で -D 埋め込み (cwd 非依存)。OV/モデル/golden 不在は test 側で [SKIP]。
matting_model_xml   = meson.project_source_root() / 'models' / 'isnet-anime' / 'model_ov_fp32.xml'
matting_golden_path = meson.project_source_root() / 'src' / 'tests' / 'data' / 'matting' / 'golden_isnet.safetensors'
# M-6: test_matting は encode_png_maybe_transparent (matting_postprocess.hpp) を
#   検証するため make_matter の実体が要る。OV 有無で matter_runner(_stub) を切り替える
#   (exe と同じ DI 設計・開発機 OV 無では stub をリンク → make_matter は nullptr)。
matting_sources = ['tests/test_matting.cpp']
if openvino_dep.found()
  matting_sources += 'server/matter_runner.cpp'
else
  matting_sources += 'server/matter_runner_stub.cpp'
endif
test_matting_exe = executable('test_matting',
  sources             : files(matting_sources),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + [
    '-DMATTING_MODEL_XML="' + matting_model_xml + '"',
    '-DMATTING_GOLDEN_PATH="' + matting_golden_path + '"',
  ],
)
# ISNet-anime は重い (CPU ~583ms/推論 x ベンチ N=7 + ロード)。既定 30s を超えうるため延伸。
test('matting', test_matting_exe, timeout : 180)

# Model B / B-5-1: IScorer / make_scorer (ScorerNet 品質スコアラ・純 cpp 結線) 契約テスト
# scorer_runner.hpp は OV 非依存 (ScorerResult を再利用するだけ・QualityScorer 本体は OV ガード越し)。
# make_scorer の実体を解決するため scorer_runner(_stub).cpp を test exe にリンクする
# (OV 有無で切替・test_matting の matter_runner(_stub).cpp 流儀をそのまま写経)。
# exe(main) には B-5-1 では登録しない (呼び出し元=生成器結線は成果物3まで来ないため未使用リンク回避)。
scorer_runner_sources = ['tests/test_scorer_runner.cpp']
if openvino_dep.found()
  scorer_runner_sources += 'server/scorer_runner.cpp'
else
  scorer_runner_sources += 'server/scorer_runner_stub.cpp'
endif
test_scorer_runner_exe = executable('test_scorer_runner',
  sources             : files(scorer_runner_sources),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('scorer_runner', test_scorer_runner_exe)

# Model B / B-5-2: 採点後処理グルー (scoring_postprocess.hpp) 単体テスト
# 純ヘッダ + fake IScorer ゆえ scorer_runner(_stub).cpp のリンク不要 (OV 条件分岐なし)。
# OV/CUDA 非依存で開発機でも SKIP なし実走する。
test_scoring_postprocess_exe = executable('test_scoring_postprocess',
  sources             : files('tests/test_scoring_postprocess.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('scoring_postprocess', test_scoring_postprocess_exe)

# 拡散 backend プラグイン枠 (diffusion_backend.hpp / backend_image_generator.hpp) 単体テスト
# 純 cpp (OV/CUDA 非依存) ゆえ開発機でも SKIP なし常時実走する。fake backend をヘッダ内に
# 定義して BackendImageGenerator の PNG 化 / set_matter/set_scorer 注入を検証し、
# registry (make_backend "sd35" 非null・generate throw / 未知名 nullptr) を検証する。
# make_backend の実体を解決するため server/diffusion_backend.cpp をリンクする。
# OV 有効ビルドでは diffusion_backend.cpp が sdxl_backend.hpp を引くが、SDXLBackend は
# make_diffusion_runner (未リンク) を要するため本 test では触らない ("sd35"/fake のみ)。
# → OV 有効時のみ diffusion_runner(_stub) をリンクして未解決シンボルを塞ぐ。
# 2-6e: backend_image_generator.hpp は server/preset.hpp (PresetPrefix) のみ include し
#   nlohmann/json には依存しない (json 読込は preset_json.hpp に分離済み) ため、本 test は
#   json_dep 不要 (従来どおり)。
diffusion_backend_test_sources = ['tests/test_diffusion_backend.cpp',
                                  'server/diffusion_backend.cpp']
if openvino_dep.found()
  # OV 有効: SDXLBackend の translation は走るが実行しない。make_diffusion_runner の
  #   実体は不要 (SDXLBackend を構築しない) だが、リンカが宣言参照を要求するため
  #   diffusion_runner_stub.cpp (nullptr 返し・CUDA 非依存) をリンクして塞ぐ。
  diffusion_backend_test_sources += 'server/diffusion_runner_stub.cpp'
endif
test_diffusion_backend_exe = executable('test_diffusion_backend',
  sources             : files(diffusion_backend_test_sources),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('diffusion_backend', test_diffusion_backend_exe)

# 2-6d: preset 解決 (server/preset.hpp) 単体テスト
# 2-6e: PresetPrefix (read_preset_prefix・server/preset_json.hpp) + BackendImageGenerator
#   注入テストを追加。read_preset_prefix が nlohmann/json を要するため、test_png_meta と
#   同型で json_dep が解決できた場合のみ登録する (wrap 不在環境では自動スキップ)。
# 純 cpp (std::filesystem + nlohmann/json) ゆえ OV/CUDA 非依存・開発機でも SKIP なし常時実走する。
if json_dep.found()
  test_preset_exe = executable('test_preset',
    sources             : files('tests/test_preset.cpp'),
    include_directories : src_inc,
    dependencies        : deps + [json_dep],
    cpp_args            : cpp_args,
  )
  test('preset', test_preset_exe)
endif

# FastConfig (FAST モードのフラグ枠・G-0b) 単体テスト
# 純 cpp (OV/CUDA 非依存) ゆえ開発機でも SKIP なし常時実走する。FastConfig 既定値と
# resolve_fast_config の env(DOLLAMA_FAST/DOLLAMA_FP8)/CLI 合成・fp8->fast 含意を検証する。
test_fast_config_exe = executable('test_fast_config',
  sources             : files('tests/test_fast_config.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('fast_config', test_fast_config_exe)

# スレッドアフィニティ単体テスト (STL のみ・常時実行)
test_affinity_exe = executable('test_affinity',
  sources             : files('tests/test_affinity.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('affinity', test_affinity_exe)

# Pipeline (Phase 1 マルチスレッド骨格) 統合テスト + ベンチ
test_pipeline_exe = executable('test_pipeline',
  sources             : files('tests/test_pipeline.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('pipeline', test_pipeline_exe, timeout : 120)

# MultiFramePipeline (Phase 4-(1) W1) 正当性テスト + 並列ベンチ
# 各段は sleep_for スタブ callable で駆動・OV/CUDA 非依存ゆえ常時実走 (SKIP なし)。
test_multi_frame_pipeline_exe = executable('test_multi_frame_pipeline',
  sources             : files('tests/test_multi_frame_pipeline.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('multi_frame_pipeline', test_multi_frame_pipeline_exe, timeout : 120)

# CharacterBible / プロンプト合成テスト
test_character_exe = executable('test_character',
  sources             : files('tests/test_character.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('character', test_character_exe)

# make_pipeline_generator フォールバック判定テスト (純 cpp・CUDA 不要、ST-5)
# 不在パス → nullptr (= StubGenerator フォールバック経路) を保証する。
# ファクトリ実装は exe と同じく CUDA 有無で切り替えてリンクする。
factory_test_cuda_sources = []
if cuda_enabled
  factory_test_cuda_sources += 'server/pipeline_generator_factory.cu'
  factory_test_cuda_sources += diffusion_cu_sources
  test_pipeline_factory_exe = executable('test_pipeline_factory',
    sources             : files(['tests/test_pipeline_factory.cpp'] + factory_test_cuda_sources),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_args,
  )
else
  test_pipeline_factory_exe = executable('test_pipeline_factory',
    sources             : files('tests/test_pipeline_factory.cpp',
                                'server/pipeline_generator_factory_stub.cpp'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
  )
endif
test('pipeline_factory', test_pipeline_factory_exe)

# safetensors 重みローダーテスト (CPU・常時実行、Phase 2 マイルストーン 2-3)
# fixture (golden.safetensors) のパスはソース相対の絶対パスをコンパイル時に埋め込む
# (テスト実行 cwd = build ディレクトリのため)。既存 cpp_args を壊さず専用引数で渡す。
golden_path = meson.project_source_root() / 'src' / 'tests' / 'data' / 'golden.safetensors'
test_safetensors_exe = executable('test_safetensors',
  sources             : files('tests/test_safetensors.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + ['-DGOLDEN_PATH="' + golden_path + '"'],
)
test('safetensors', test_safetensors_exe)

# PNG エンコーダ (RGB8 / RGBA8) テスト (M-3 RGBA 透過 PNG 追加)
# 純 C++ (CUDA/OpenVINO/JSON 非依存)・常時実行。
test_png_exe = executable('test_png',
  sources             : files('tests/test_png.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('png', test_png_exe)

# PNG メタ往復 (character-bible-spec §7 tEXt 焼き込み) テスト + ベンチ
# 純 C++ (CUDA/OpenVINO 非依存)・常時実行。JSON は nlohmann/json (json_dep)。
# json_dep が解決できた場合のみ登録する (wrap 不在環境では自動スキップ)。
if json_dep.found()
  test_png_meta_exe = executable('test_png_meta',
    sources             : files('tests/test_png_meta.cpp'),
    include_directories : src_inc,
    dependencies        : deps + [json_dep],
    cpp_args            : cpp_args,
  )
  test('png_meta', test_png_meta_exe)
endif

# EulerDiscreteScheduler テスト (純 C++・CUDA 不要、Phase 2 マイルストーン 2-5)
# golden (unet_io.safetensors) のパスをコンパイル時に -D 埋め込み (cwd 非依存)。
# golden 不在時は [SKIP] return 0 (test_scheduler 側で判定)。
unet_io_path = meson.project_source_root() / 'src' / 'tests' / 'data' / 'unet_io.safetensors'
test_scheduler_exe = executable('test_scheduler',
  sources             : files('tests/test_scheduler.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + ['-DUNET_IO_PATH="' + unet_io_path + '"'],
)
test('scheduler', test_scheduler_exe)

# Anima RoPE 表生成テスト (純 C++・CUDA 不要・Anima A2-P K6)
# golden 突合は環境変数 DOLLAMA_ANIMA_GOLDEN (未設定なら SKIP して exit 0)。
test_anima_rope_exe = executable('test_anima_rope',
  sources             : files('tests/test_anima_rope.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('anima_rope', test_anima_rope_exe)

# Anima K5: BF16->FP16 変換・cast 計数 (bf16.hpp) と重み名表 / FP32-FP16 経路分類 (anima_dit_names.hpp)。純 C++。
# 実重み計数は環境変数 DOLLAMA_ANIMA_WEIGHTS (未設定なら SKIP・設定済みで読めなければ FAIL)。
test_anima_bf16_exe = executable('test_anima_bf16',
  sources             : files('tests/test_anima_bf16.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('anima_bf16', test_anima_bf16_exe, timeout : 300)

# 名前表は P2 名対応表 JSON を読んで突合する (nlohmann/json が解決できた場合のみ登録)。
if json_dep.found()
  anima_name_map_json = meson.project_source_root() / 'docs' / 'logs' / 'anima-a2' / 'prep' / 'p2' / 'anima_name_map.json'
  test_anima_dit_names_exe = executable('test_anima_dit_names',
    sources             : files('tests/test_anima_dit_names.cpp'),
    include_directories : src_inc,
    dependencies        : deps + [json_dep],
    cpp_args            : cpp_args + ['-DANIMA_NAME_MAP_JSON="' + anima_name_map_json + '"'],
  )
  test('anima_dit_names', test_anima_dit_names_exe)

  # Anima A2-2 / H1: AnimaBlockConfig (既定 F32・from_env・不正値エラー) と parity_common (指標・判定・json 読み込み) の単体テスト。
  # 純 C++・CUDA 不要。
  test_anima_block_config_exe = executable('test_anima_block_config',
    sources             : files('tests/test_anima_block_config.cpp'),
    include_directories : src_inc,
    dependencies        : deps + [json_dep],
    cpp_args            : cpp_args,
  )
  test('anima_block_config', test_anima_block_config_exe)
endif

# BitNet b1.58 モデル定義テスト + forward ベンチ (純 C++・CUDA 不要、Phase 4 #2)
# bitnet.hpp は STL のみで自己完結 (量子化 / RMSNorm / 参照 forward)。
# fixture / -D 埋め込み不要 (固定 seed の決定的テスト)。
test_bitnet_exe = executable('test_bitnet',
  sources             : files('tests/test_bitnet.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
# 参照 forward は naive (重み毎回 re-quantize + lm_head 4999x512) で重く、
# ベンチ (5 回 forward x ~19s) を含めると ~2 分かかる。既定 30s を大きく超えるため延伸。
test('bitnet', test_bitnet_exe, timeout : 600)

# BitNet d80m config (容量増・施策 D) 疎通テスト (純 C++・CUDA 不要)
# -DDOLLAMA_BITNET_ARCH=1 でアーキを d80m (N_LAYERS=16 / FFN_DIM=2464) に切替えてビルドし、
# default ビルド (test_bitnet) を一切壊さず、d80m 構成の param_count 厳密検証 +
# host forward 疎通 + safetensors 往復を検証する。
# 一時 safetensors の書き出し先はビルドディレクトリ配下 (-DD80M_TMP_PATH)。
d80m_tmp_path = meson.current_build_dir() / 'test_bitnet_d80m_tmp.safetensors'
test_bitnet_d80m_exe = executable('test_bitnet_d80m',
  sources             : files('tests/test_bitnet_d80m.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + [
    '-DDOLLAMA_BITNET_ARCH=1',
    '-DD80M_TMP_PATH="' + d80m_tmp_path + '"',
  ],
)
# d80m (16 層) の ternary 参照 forward は default の 2 倍重い。既定 30s を超えうるため延伸。
test('bitnet_d80m', test_bitnet_d80m_exe, timeout : 600)

# タグトークナイザテスト (純 C++・CUDA/OpenVINO 非依存、Phase 4 dense #3)
# vocab.json は data/bitnet/ にリポジトリ追跡済 (必須・不在なら fail)。
# pairs.*.jsonl は実回帰用 (不在時は test 側で [SKIP])。パスは -D 埋め込み (cwd 非依存)。
tok_vocab_path = meson.project_source_root() / 'data' / 'bitnet' / 'vocab.json'
tok_train_path = meson.project_source_root() / 'data' / 'bitnet' / 'pairs.train.jsonl'
tok_val_path   = meson.project_source_root() / 'data' / 'bitnet' / 'pairs.val.jsonl'
test_tokenizer_exe = executable('test_tokenizer',
  sources             : files('tests/test_tokenizer.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + [
    '-DVOCAB_PATH="' + tok_vocab_path + '"',
    '-DPAIRS_TRAIN_PATH="' + tok_train_path + '"',
    '-DPAIRS_VAL_PATH="' + tok_val_path + '"',
  ],
)
test('tokenizer', test_tokenizer_exe, timeout : 120)

# BitNet dense (FP32) 推論テスト (純 C++・CUDA/OpenVINO 非依存、Phase 4 dense #6)
# dense forward + greedy デコードを PyTorch golden と数値突合する。
# 重み (bitnet_dense_fp32.safetensors) / golden (golden/*.safetensors) は gitignore 対象。
# パスは -D 埋め込み (cwd 非依存)。いずれか不在なら test 側で [SKIP] (CI でビルド緑維持)。
# naive 参照 forward を greedy で複数ステップ回すため重い (既定 30s 超) -> timeout 延伸。
bn_weights_path = meson.project_source_root() / 'data' / 'bitnet' / 'bitnet_dense_fp32.safetensors'
bn_logits_path  = meson.project_source_root() / 'data' / 'bitnet' / 'golden' / 'logits_golden.safetensors'
bn_gen_path     = meson.project_source_root() / 'data' / 'bitnet' / 'golden' / 'gen_golden.safetensors'
# Phase 4 A (A3) 同一性条件付き版: 別重み + identity_ 別 golden + vocab.json。
# vocab は generate_with_identity の prompt 組み立て (tag_to_id + scene greedy) に必要。
bn_id_weights_path = meson.project_source_root() / 'data' / 'bitnet' / 'bitnet_dense_identity_fp32.safetensors'
bn_id_logits_path  = meson.project_source_root() / 'data' / 'bitnet' / 'golden' / 'logits_golden_identity.safetensors'
bn_id_gen_path     = meson.project_source_root() / 'data' / 'bitnet' / 'golden' / 'gen_golden_identity.safetensors'
bn_vocab_path      = meson.project_source_root() / 'data' / 'bitnet' / 'vocab.json'
test_bitnet_infer_exe = executable('test_bitnet_infer',
  sources             : files('tests/test_bitnet_infer.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + [
    '-DWEIGHTS_PATH="' + bn_weights_path + '"',
    '-DLOGITS_GOLDEN_PATH="' + bn_logits_path + '"',
    '-DGEN_GOLDEN_PATH="' + bn_gen_path + '"',
    '-DIDENTITY_WEIGHTS_PATH="' + bn_id_weights_path + '"',
    '-DIDENTITY_LOGITS_GOLDEN_PATH="' + bn_id_logits_path + '"',
    '-DIDENTITY_GEN_GOLDEN_PATH="' + bn_id_gen_path + '"',
    '-DVOCAB_PATH="' + bn_vocab_path + '"',
  ],
)
test('bitnet_infer', test_bitnet_infer_exe, timeout : 600)

# BitNet dense 推論プロファイラ (Tier 1 速度最適化・計測専用 exe・test 非登録)
# 本番 bitnet.hpp は無改変・public API (forward / forward_fast) 経由。
# double 参照経路と float32+AVX2 高速パスの seq8/32/63 中央値と倍率を出す。
# 重み (bitnet_dense_fp32.safetensors) 不在時は health に skip 終了 (return 0)。
prof_bitnet_exe = executable('prof_bitnet',
  sources             : files('tests/prof_bitnet.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + ['-DWEIGHTS_PATH="' + bn_weights_path + '"'],
)

# ----------------------------------------------------------------
# CPU トポロジ自動検出 (core/cpu_topology.hpp)
# ----------------------------------------------------------------
# 列挙のみ担当 (Win32 GetLogicalProcessorInformationEx / Linux sysfs best-effort)。
# アフィニティ設定は core/affinity.hpp を流用。roadmap L221 HW 環境抽象化の基盤。

# 構造的健全性テスト (純 C++・常時実行。Win32 不在環境は [SKIP] return 0)。
test_cpu_topology_exe = executable('test_cpu_topology',
  sources             : files('tests/test_cpu_topology.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args,
)
test('cpu_topology', test_cpu_topology_exe)

# CPU LM 推論 Tier 2 前提計測 (計測専用 exe・test 非登録・prof_bitnet と同じ扱い)。
# forward_fast を制御ピン留め (単一論理 / 物理スケール / HT 同居 / P vs E) で計時。
# マスクは cpu_topology.hpp の自動検出で決定 (決め打ちマスク排除)。
# WEIGHTS パスは prof_bitnet と同様に -D 埋め込み。重み不在時は健全に skip。
prof_cpu_topology_exe = executable('prof_cpu_topology',
  sources             : files('tests/prof_cpu_topology.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + ['-DWEIGHTS_PATH="' + bn_weights_path + '"'],
)

# BitNet dense INT8 推論テスト (Phase 4 圧縮実験・重みのみ INT8)
# bitnet_dense_fp32 の FP32 射影 8 本を per-row INT8 量子化し、FP32 golden と
# 突合して劣化 (logits corr / 生成一致率) を数値化する。重み/golden は dense #6 と
# 同一ファイルを流用 (-D は bn_weights_path / bn_logits_path / bn_gen_path 再利用)。
test_bitnet_int8_exe = executable('test_bitnet_int8',
  sources             : files('tests/test_bitnet_int8.cpp'),
  include_directories : src_inc,
  dependencies        : deps,
  cpp_args            : cpp_args + [
    '-DWEIGHTS_PATH="' + bn_weights_path + '"',
    '-DLOGITS_GOLDEN_PATH="' + bn_logits_path + '"',
    '-DGEN_GOLDEN_PATH="' + bn_gen_path + '"',
  ],
)
test('bitnet_int8', test_bitnet_int8_exe, timeout : 600)

# CUDA 疎通テスト + vector_add ベンチ (Phase 2 マイルストーン 2-0 / 2-1)
# .cu を含むため CUDA 言語が有効なときのみビルドする。
if cuda_enabled
  # cpp_args は cpp ソース用なので、.cu には cuda_args で -DHAVE_CUDA を渡す。
  # (cuda_args はファイル冒頭で定義済み。テスト群でもそれを使う。)
  cuda_test_args = cuda_args

  test_cuda_smoke_exe = executable('test_cuda_smoke',
    sources             : files('tests/test_cuda_smoke.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('cuda_smoke', test_cuda_smoke_exe)

  # Anima K5 デバイス部: BF16 safetensors -> デバイス FP16 / FP32 (anima_weights.cpp)。
  # カーネル無し・ホスト API のみで、名前表 (anima_dit_names.hpp) が C++17 機能を使うため .cu ではなく
  # .cpp (C++20) でビルドし cuda_dep (cudart) をリンクする (test_bitnet_gpu と同じ形)。
  # 実重みは環境変数 DOLLAMA_ANIMA_WEIGHTS (未設定なら SKIP・設定済みで読めなければ FAIL)。
  test_anima_weights_exe = executable('test_anima_weights',
    sources             : files('tests/test_anima_weights.cpp', 'infer/anima_weights.cpp'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
  )
  test('anima_weights', test_anima_weights_exe, timeout : 600)

  # Anima A2-2 / H1: DiT block (anima_block.cpp = 既存カーネルを呼ぶホスト層) と golden parity ハーネス。
  # test_bitnet_gpu 型: .cpp (C++20) として cuda_dep をリンクし、カーネルの .cu は個別にリンクする (新しい .cu は無い)。
  # 入力は環境変数 7 本 (DOLLAMA_ANIMA_WEIGHTS / _SLIM / _SLIM_U / _RULER / _RULER_U / _NFLOOR / _NFLOOR_U)。
  # 全部未設定なら SKIP (exit 0)・一部だけなら FAIL。結果行は [A22] ... (32 組)。
  # 並行実行しない (VRAM 約 4.6GB 常駐 + 約 0.3GB workspace)。json_dep が必要。
  if json_dep.found()
    test_anima_block_parity_exe = executable('test_anima_block_parity',
      sources             : files('tests/test_anima_block_parity.cpp', 'infer/anima_block.cpp', 'infer/anima_weights.cpp',
                                  'kernels/gemm.cu', 'kernels/activation.cu', 'kernels/attention.cu', 'kernels/attention_fast.cu',
                                  'kernels/dit_misc.cu', 'kernels/gated_residual_add.cu', 'kernels/ln_modulate.cu',
                                  'kernels/rms_norm_rows.cu', 'kernels/rope_apply.cu'),
      include_directories : src_inc,
      dependencies        : deps + [json_dep],
      cpp_args            : cpp_args,
      cuda_args           : cuda_test_args,
    )
    test('anima_block_parity', test_anima_block_parity_exe, timeout : 900, is_parallel : false)
  endif

  # dense FP16 GEMM テスト + ベンチ (Phase 2 マイルストーン 2-2-1)
  # gemm.cu をテストと一緒にビルドして launch_gemm_fp16 をリンクする。
  test_gemm_exe = executable('test_gemm',
    sources             : files('tests/test_gemm.cu', 'kernels/gemm.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('gemm', test_gemm_exe, timeout : 600)

  # 要素ごと活性化 (SiLU / GeLU) テスト + ベンチ (Phase 2 マイルストーン 2-2-2)
  # activation.cu をテストと一緒にビルドして launch_silu / launch_gelu をリンクする。
  test_activation_exe = executable('test_activation',
    sources             : files('tests/test_activation.cu', 'kernels/activation.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('activation', test_activation_exe)

  # GroupNorm テスト + ベンチ (Phase 2 マイルストーン 2-2-3)
  # groupnorm.cu をテストと一緒にビルドして launch_group_norm をリンクする。
  # G-4k S1b: GN+SiLU 融合の参照 (mb→launch_silu) 用に activation.cu もリンク。
  test_groupnorm_exe = executable('test_groupnorm',
    sources             : files('tests/test_groupnorm.cu', 'kernels/groupnorm.cu',
                                'kernels/activation.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('groupnorm', test_groupnorm_exe)

  # Conv2d テスト + ベンチ (Phase 2 マイルストーン 2-2-4)
  test_conv2d_exe = executable('test_conv2d',
    sources             : files('tests/test_conv2d.cu', 'kernels/conv2d.cu', 'kernels/gemm.cu',
                          'kernels/device_arena.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('conv2d', test_conv2d_exe)
  test('conv2d_batch_on', test_conv2d_exe, env : ['DOLLAMA_CONV_BATCH=1'])

  # Attention テスト + ベンチ (Phase 2 マイルストーン 2-2-5)
  test_attention_exe = executable('test_attention',
    sources             : files('tests/test_attention.cu', 'kernels/attention.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('attention', test_attention_exe, timeout : 120)

  # Attention 高速バリアント (launch_attention_fast) テスト + ベンチ (FAST モード G-3k)
  # attention.cu (既存 golden 経路) と attention_fast.cu (fast) を両方リンクし、
  # fast を既存出力と SSIM>=0.9999 で突合する。4096 self を回すため timeout を延長。
  test_attention_fast_exe = executable('test_attention_fast',
    sources             : files('tests/test_attention_fast.cu', 'kernels/attention.cu', 'kernels/attention_fast.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('attention_fast', test_attention_fast_exe, timeout : 300)

  # Elementwise (residual add / nearest upsample 2x) テスト + ベンチ (Phase 2 マイルストーン 2-4)
  test_elementwise_exe = executable('test_elementwise',
    sources             : files('tests/test_elementwise.cu', 'kernels/elementwise.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('elementwise', test_elementwise_exe)

  # LayerNorm テスト + ベンチ (Phase 2 マイルストーン 2-5 / UNet Transformer2D)
  test_layernorm_exe = executable('test_layernorm',
    sources             : files('tests/test_layernorm.cu', 'kernels/layernorm.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('layernorm', test_layernorm_exe)

  # GEGLU テスト + ベンチ (Phase 2 マイルストーン 2-5 / UNet FeedForward)
  test_geglu_exe = executable('test_geglu',
    sources             : files('tests/test_geglu.cu', 'kernels/geglu.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('geglu', test_geglu_exe)

  # sinusoidal time embedding テスト + ベンチ (Phase 2 マイルストーン 2-5 / UNet)
  test_timeembed_exe = executable('test_timeembed',
    sources             : files('tests/test_timeembed.cu', 'kernels/timeembed.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('timeembed', test_timeembed_exe)

  # ----------------------------------------------------------------
  # Anima A2-1: DiT 部品カーネル群 (各カーネル 1 exe・既存ターゲットのソースには混ぜない)
  # 合成入力 + CPU 参照 (golden 非依存)。massive activation (2.7e5) 入力を含む。
  # ----------------------------------------------------------------
  test_ln_modulate_exe = executable('test_ln_modulate',
    sources             : files('tests/test_ln_modulate.cu', 'kernels/ln_modulate.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('ln_modulate', test_ln_modulate_exe)

  test_gated_residual_add_exe = executable('test_gated_residual_add',
    sources             : files('tests/test_gated_residual_add.cu', 'kernels/gated_residual_add.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('gated_residual_add', test_gated_residual_add_exe)

  test_rms_norm_rows_exe = executable('test_rms_norm_rows',
    sources             : files('tests/test_rms_norm_rows.cu', 'kernels/rms_norm_rows.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('rms_norm_rows', test_rms_norm_rows_exe)

  test_rope_apply_exe = executable('test_rope_apply',
    sources             : files('tests/test_rope_apply.cu', 'kernels/rope_apply.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('rope_apply', test_rope_apply_exe)

  # dit_misc: FP16->FP32 / embedding gather / timestep FP32 / split-merge heads。
  # plain add は既存 launch_add (elementwise.cu) を再確認するため同梱。
  test_dit_misc_exe = executable('test_dit_misc',
    sources             : files('tests/test_dit_misc.cu', 'kernels/dit_misc.cu',
                                'kernels/elementwise.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('dit_misc', test_dit_misc_exe)

  # launch_gemm_fp16_out_f32 / launch_gemm_f32_pure (gemm.cu 末尾追加分)。
  # K=8192 の CPU 参照を含むため timeout を延長。
  test_gemm_f32out_exe = executable('test_gemm_f32out',
    sources             : files('tests/test_gemm_f32out.cu', 'kernels/gemm.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('gemm_f32out', test_gemm_f32out_exe, timeout : 300)

  # broadcast bias add テスト + ベンチ (Phase 2 マイルストーン 2-5 / UNet)
  # G-4k S2: 融合カーネルの P2 参照 2 パスに launch_add を使うため elementwise.cu も同梱。
  test_bias_add_exe = executable('test_bias_add',
    sources             : files('tests/test_bias_add.cu', 'kernels/bias_add.cu',
                                'kernels/elementwise.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('bias_add', test_bias_add_exe)

  # device_arena (G-8k S1a) チャンク連結型 bump アリーナ テスト
  # 既定 (プール有効) と キルスイッチ DOLLAMA_POOL=0 の 2 経路を、同一 exe の
  # 別プロセス実行で検査する (pool 判定は getenv 初回キャッシュのため 1 プロセスで混ぜられない)。
  test_device_arena_exe = executable('test_device_arena',
    sources             : files('tests/test_device_arena.cu', 'kernels/device_arena.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )
  test('device_arena', test_device_arena_exe)
  test('device_arena_pool_off', test_device_arena_exe, env : ['DOLLAMA_POOL=0'])

  # VAE decoder ゴールデン突合テスト + レイテンシ計測 (Phase 2 マイルストーン 2-4 本体)
  # vae_decode.cu と全プリミティブ .cu を一緒にビルドしてリンクする。
  # ゴールデンパスはソース相対の絶対パスをコンパイル時に -D 埋め込み (cwd 非依存)。
  vae_weights_path = meson.project_source_root() / 'src' / 'tests' / 'data' / 'vae_weights.safetensors'
  vae_io_path      = meson.project_source_root() / 'src' / 'tests' / 'data' / 'vae_io.safetensors'
  test_vae_decode_exe = executable('test_vae_decode',
    sources             : files(
      'tests/test_vae_decode.cu',
      'kernels/vae_decode.cu',
      'kernels/conv2d.cu',
      'kernels/device_arena.cu',  # G-8k S1b: conv2d im2col が bump アリーナを使う
      'kernels/groupnorm.cu',
      'kernels/activation.cu',
      'kernels/attention.cu',
      'kernels/gemm.cu',
      'kernels/elementwise.cu',
    ),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args + [
      '-DVAE_WEIGHTS_PATH="' + vae_weights_path + '"',
      '-DVAE_IO_PATH="' + vae_io_path + '"',
    ],
  )
  # 重い GPU テスト (UNet 重み 5.1GB 常駐) は is_parallel:false で単独実行。
  # 複数の 5GB テストが並列に走ると VRAM (16GB) を食い潰し OOM/タイムアウトするため。
  test('vae_decode', test_vae_decode_exe, timeout : 300, is_parallel : false)

  # UNet2DConditionModel ゴールデン突合テスト + 1step レイテンシ計測 (Phase 2 マイルストーン 2-5)
  # unet.cu と全プリミティブ .cu を一緒にビルドしてリンクする。
  # ゴールデンパスはソース相対の絶対パスをコンパイル時に -D 埋め込み (cwd 非依存)。
  unet_weights_path = meson.project_source_root() / 'src' / 'tests' / 'data' / 'unet_weights.safetensors'
  unet_io_path2     = meson.project_source_root() / 'src' / 'tests' / 'data' / 'unet_io.safetensors'
  test_unet_exe = executable('test_unet',
    sources             : files(
      'tests/test_unet.cu',
      'infer/unet.cu',
      'kernels/conv2d.cu',
      'kernels/device_arena.cu',  # G-8k S1b: conv2d im2col が bump アリーナを使う
      'kernels/groupnorm.cu',
      'kernels/layernorm.cu',
      'kernels/activation.cu',
      'kernels/geglu.cu',
      'kernels/attention.cu',
      'kernels/attention_fast.cu',
      'kernels/gemm.cu',
      'kernels/elementwise.cu',
      'kernels/bias_add.cu',
      'kernels/timeembed.cu',
    ),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args + [
      '-DUNET_WEIGHTS_PATH="' + unet_weights_path + '"',
      '-DUNET_IO_PATH="' + unet_io_path2 + '"',
    ],
  )
  test('unet', test_unet_exe, timeout : 600, is_parallel : false)

  # UNet FAST モード (G-3k-wire) e2e ゲート。attn_fast の call site 結線を検証する。
  # test_unet と同一ソース群 + attention_fast.cu (fast バリアント) を追加リンク。
  test_unet_fast_exe = executable('test_unet_fast',
    sources             : files(
      'tests/test_unet_fast.cu',
      'infer/unet.cu',
      'kernels/conv2d.cu',
      'kernels/device_arena.cu',  # G-8k S1b: conv2d im2col が bump アリーナを使う
      'kernels/groupnorm.cu',
      'kernels/layernorm.cu',
      'kernels/activation.cu',
      'kernels/geglu.cu',
      'kernels/attention.cu',
      'kernels/attention_fast.cu',
      'kernels/gemm.cu',
      'kernels/elementwise.cu',
      'kernels/bias_add.cu',
      'kernels/timeembed.cu',
    ),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args + [
      '-DUNET_WEIGHTS_PATH="' + unet_weights_path + '"',
      '-DUNET_IO_PATH="' + unet_io_path2 + '"',
    ],
  )
  test('unet_fast', test_unet_fast_exe, timeout : 600, is_parallel : false)

  # ランタイム LoRA (L-2) 重みレベル検証テスト。合成 base + LoRA safetensors を
  # ビルドディレクトリ (LORA_TMP_DIR) に書き出し、load_lora_modules (lora.hpp) →
  # unet_apply_loras / unet_clear_loras の parity / revert bit-exact / stack /
  # skip・throw をゲート化する。SDXL 実走・golden 不要 (合成データで自己完結)。
  # unet.cu の常駐ハンドル API を使うため test_unet と同じソース群をリンクする。
  # Windows の '\' は -D 文字列リテラル内で C エスケープに化けるため '/' へ正規化する。
  lora_tmp_dir = meson.current_build_dir().replace('\\', '/')
  test_lora_runtime_exe = executable('test_lora_runtime',
    sources             : files(
      'tests/test_lora_runtime.cu',
      'infer/unet.cu',
      'kernels/conv2d.cu',
      'kernels/device_arena.cu',  # G-8k S1b: conv2d im2col が bump アリーナを使う
      'kernels/groupnorm.cu',
      'kernels/layernorm.cu',
      'kernels/activation.cu',
      'kernels/geglu.cu',
      'kernels/attention.cu',
      'kernels/attention_fast.cu',
      'kernels/gemm.cu',
      'kernels/elementwise.cu',
      'kernels/bias_add.cu',
      'kernels/timeembed.cu',
    ),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args + [
      '-DLORA_TMP_DIR="' + lora_tmp_dir + '"',
    ],
  )
  test('lora_runtime', test_lora_runtime_exe, timeout : 120)

  # FAST 診断用 warm ベンチ (計測専用・test 未登録)。常駐ハンドル API で重み再転送なしの
  # warm per-step を fast on/off 比較する。既存テスト無改変。
  prof_unet_fast_warm_exe = executable('prof_unet_fast_warm',
    sources             : files(
      'tests/prof_unet_fast_warm.cu',
      'infer/unet.cu',
      'kernels/conv2d.cu',
      'kernels/device_arena.cu',  # G-8k S1b: conv2d im2col が bump アリーナを使う
      'kernels/groupnorm.cu',
      'kernels/layernorm.cu',
      'kernels/activation.cu',
      'kernels/geglu.cu',
      'kernels/attention.cu',
      'kernels/attention_fast.cu',
      'kernels/gemm.cu',
      'kernels/elementwise.cu',
      'kernels/bias_add.cu',
      'kernels/timeembed.cu',
    ),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args + [
      '-DUNET_WEIGHTS_PATH="' + unet_weights_path + '"',
      '-DUNET_IO_PATH="' + unet_io_path2 + '"',
    ],
  )

  # 拡散ループ結線 (DiffusionPipeline) smoke + フルベンチ (Phase 2 マイルストーン 2-6a)
  # diffusion.cu + unet.cu + vae_decode.cu + 全プリミティブ .cu を一括ビルドしてリンクする。
  # golden 埋め込みは unet_io.safetensors (UNET_IO_PATH) を使い回す。
  # 重みパス (UNET_WEIGHTS_PATH / VAE_WEIGHTS_PATH / UNET_IO_PATH) は -D 埋め込み。
  diff_unet_w  = meson.project_source_root() / 'src' / 'tests' / 'data' / 'unet_weights.safetensors'
  diff_vae_w   = meson.project_source_root() / 'src' / 'tests' / 'data' / 'vae_weights.safetensors'
  diff_unet_io = meson.project_source_root() / 'src' / 'tests' / 'data' / 'unet_io.safetensors'
  test_diffusion_exe = executable('test_diffusion',
    sources             : files(['tests/test_diffusion.cu'] + diffusion_cu_sources),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args + [
      '-DUNET_WEIGHTS_PATH="' + diff_unet_w + '"',
      '-DVAE_WEIGHTS_PATH="' + diff_vae_w + '"',
      '-DUNET_IO_PATH="' + diff_unet_io + '"',
    ],
  )
  test('diffusion', test_diffusion_exe, timeout : 600, is_parallel : false)

  # G-8k S4: e2e アリーナ A/B 計測ハーネス (計測専用・test 未登録)。
  # 同一プロセスで N 枚連続生成し、プロセス GPU peak (cudaMemGetInfo) と
  # device_arena 統計の画像ごとデルタを出す。被験コードは無改変。
  prof_arena_e2e_exe = executable('prof_arena_e2e',
    sources             : files(['tests/prof_arena_e2e.cu'] + diffusion_cu_sources),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args + [
      '-DUNET_WEIGHTS_PATH="' + diff_unet_w + '"',
      '-DVAE_WEIGHTS_PATH="' + diff_vae_w + '"',
      '-DUNET_IO_PATH="' + diff_unet_io + '"',
    ],
  )

  # E-0: VAE scaling_factor A/B 実走プローブ (計測専用・test 未登録)。
  # 重みパスは argv 経由 (CLIP/TextConditioner を経由しない golden generate() 直叩き)。
  prof_e0_vae_scaling_exe = executable('prof_e0_vae_scaling',
    sources             : files(['tests/prof_e0_vae_scaling.cu'] + diffusion_cu_sources),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args,
  )

  # FAST モード G-2k S3c: CFG batch2 on/off パリティゲート (generate_txt2img 縦通し)。
  # batch2=off / batch2=on を逐次実行し (VRAM 二重常駐回避) 最終 RGB の SSIM を突合する。
  # 依存ソース・-D 埋め込みは test_diffusion と同型。CUDA 依存ゆえ with_cuda gate 内。
  test_diffusion_batch2_exe = executable('test_diffusion_batch2',
    sources             : files(['tests/test_diffusion_batch2.cu'] + diffusion_cu_sources),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args + [
      '-DUNET_WEIGHTS_PATH="' + diff_unet_w + '"',
      '-DVAE_WEIGHTS_PATH="' + diff_vae_w + '"',
      '-DUNET_IO_PATH="' + diff_unet_io + '"',
    ],
  )
  test('diffusion_batch2', test_diffusion_batch2_exe, timeout : 600, is_parallel : false)

  # PipelineGenerator (DiffusionPipeline -> IImageGenerator アダプタ) テスト (Phase 2 / 2-6a ST-3+ST-4)
  # pipeline_generator.hpp は HAVE_CUDA ガード越しに diffusion.cuh を include するため
  # .cu (nvcc 経由) でビルドする。リンクするソースは test_diffusion と同一 (diffusion.cu +
  # unet.cu + vae_decode.cu + 全プリミティブ)。重みパスは -D 埋め込み (cwd 非依存)。
  test_pipeline_generator_exe = executable('test_pipeline_generator',
    sources             : files(['tests/test_pipeline_generator.cu'] + diffusion_cu_sources),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_test_args + [
      '-DUNET_WEIGHTS_PATH="' + diff_unet_w + '"',
      '-DVAE_WEIGHTS_PATH="' + diff_vae_w + '"',
      '-DUNET_IO_PATH="' + diff_unet_io + '"',
    ],
  )
  test('pipeline_generator', test_pipeline_generator_exe, timeout : 600, is_parallel : false)

  # BitNet dense (FP32) GPU 推論テスト (Phase 4 #6-GPU / T2)
  # class BitNetGpuInfer (bitnet_gpu.cuh) + device forward 本体 (bitnet_gpu.cu) を
  # 同一重みで CPU 版 BitNetDenseInfer と突合する (CPU を golden 代わりに使うため
  # PyTorch golden は不要)。test 本体は .cpp だが BitNetGpuInfer が cudaMalloc/cublas を
  # 呼ぶため infer/bitnet_gpu.cu を同時リンクし cuda_dep (cudart/cublas) を依存に取る。
  # 重み (bitnet_dense{,_identity}_fp32.safetensors) / vocab.json は gitignore 対象。
  # 不在 or 例外 (GPU 不在含む) なら test 側で [SKIP] (CI でビルド緑維持)。
  test_bitnet_gpu_exe = executable('test_bitnet_gpu',
    sources             : files('tests/test_bitnet_gpu.cpp', 'infer/bitnet_gpu.cu'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args + [
      '-DWEIGHTS_PATH="' + bn_weights_path + '"',
      '-DIDENTITY_WEIGHTS_PATH="' + bn_id_weights_path + '"',
      '-DVOCAB_PATH="' + bn_vocab_path + '"',
    ],
    cuda_args           : cuda_test_args,
  )
  # CPU 版を golden 代わりに greedy 生成を複数回回すため重い (CPU naive forward x ステップ)。
  test('bitnet_gpu', test_bitnet_gpu_exe, timeout : 600)
endif

# ----------------------------------------------------------------
# Txt2ImgGenerator (本物の text->image) エンドツーエンドテスト (Phase 2-6b Stage F)
# ----------------------------------------------------------------
# txt2img_generator.hpp は OV 依存 (HAVE_OPENVINO ガード越し) かつ拡散ループを
# 純 cpp interface IDiffusionRunner 越しに呼ぶ。よって test 本体は .cpp (cl) でビルドし、
# runner の実体だけ CUDA 有無で切り替えてリンクする:
#   - CUDA 有効: diffusion_runner.cu + 全カーネル .cu を一緒にリンク (nvcc 経由)。
#   - CUDA 無効: diffusion_runner_stub.cpp をリンク (test は HAVE_CUDA 未定義で [SKIP])。
# アセット (OV tokenizer/encoder L/G + tokenizers.dll + unet/vae 重み + embeds) は
# -D 埋め込み (cwd 非依存)。不在なら test 側で [SKIP] (CI ビルド緑維持)。
# tokenizers.dll は test_text_conditioner と同じ scripts/archives/dollma_find_ov_tokenizers_dll.py 検出を流用。
txt2img_unet_w  = meson.project_source_root() / 'src' / 'tests' / 'data' / 'unet_weights.safetensors'
txt2img_vae_w   = meson.project_source_root() / 'src' / 'tests' / 'data' / 'vae_weights.safetensors'
txt2img_embeds  = meson.project_source_root() / 'src' / 'tests' / 'data' / 'unet_io.safetensors'
txt2img_defines = [
  '-DTOKENIZER_L_XML="' + sdxl_tok_l_xml + '"',
  '-DTOKENIZER_G_XML="' + sdxl_tok_g_xml + '"',
  '-DENCODER_L_XML="' + sdxl_enc_l_xml + '"',
  '-DENCODER_G_XML="' + sdxl_enc_g_xml + '"',
  '-DTOKENIZERS_DLL="' + ov_tok_dll + '"',
  '-DUNET_WEIGHTS_PATH="' + txt2img_unet_w + '"',
  '-DVAE_WEIGHTS_PATH="' + txt2img_vae_w + '"',
  '-DEMBEDS_PATH="' + txt2img_embeds + '"',
]
if cuda_enabled
  test_txt2img_exe = executable('test_txt2img',
    sources             : files(['tests/test_txt2img.cpp', 'server/diffusion_runner.cu'] + diffusion_cu_sources),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args + txt2img_defines,
    cuda_args           : cuda_args,
  )
else
  test_txt2img_exe = executable('test_txt2img',
    sources             : files('tests/test_txt2img.cpp', 'server/diffusion_runner_stub.cpp'),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args + txt2img_defines,
  )
endif
# 20step 実走 (UNet 5.1GB 常駐 + OV ロード) を見込み大きめ timeout。test_diffusion と同等。
test('txt2img', test_txt2img_exe, timeout : 600, is_parallel : false)

# E-0: illustrious-xl preset で実プロンプト txt2img A/B (計測専用・test 未登録)。
# アセットパスはハードコード (cwd = リポジトリルート前提) のため -D 埋め込みしない。
if cuda_enabled
  prof_e0_txt2img_exe = executable('prof_e0_txt2img',
    sources             : files(['tests/prof_e0_txt2img.cpp', 'server/diffusion_runner.cu',
                                  'server/scorer_runner.cpp'] + diffusion_cu_sources),
    include_directories : src_inc,
    dependencies        : deps,
    cpp_args            : cpp_args,
    cuda_args           : cuda_args,
  )
endif

# HTTP サーバー (OpenAI Images 互換) テスト — 純 C++・CUDA/OpenVINO 非依存・常時実行
# StubGenerator を注入し httplib::Server を bind_to_any_port で起動して自己リクエスト。
if http_enabled
  test_http_exe = executable('test_http',
    sources             : files('tests/test_http.cpp', 'server/api.cpp'),
    include_directories : src_inc,
    dependencies        : deps + http_deps,
    cpp_args            : cpp_args + http_cpp_args,
  )
  test('http', test_http_exe, timeout : 60)
endif

# Windows: OpenVINO DLL を build/src/ にコピーして PATH 設定なしで実行できるようにする
if ov_dll_dir != ''
  custom_target('copy_openvino_dlls',
    output           : '.openvino_dlls_copied',
    command          : [
      'powershell', '-NoProfile', '-NonInteractive', '-Command',
      'Copy-Item -Path "' + ov_dll_dir + '/*.dll" -Destination "' +
      meson.current_build_dir() + '" -Force; New-Item -Force -ItemType File "@OUTPUT@" | Out-Null',
    ],
    build_by_default : true,
    depends          : exe,
  )
endif

# ----------------------------------------------------------------
# CLI 生成モード (build_image_generator / write_png_file) テスト (純 cpp)
# ----------------------------------------------------------------
# cli_generate.hpp は make_pipeline_generator (ファクトリ) を呼び、CUDA+OV 双方有効時のみ
# Txt2ImgGenerator (→ make_diffusion_runner) を参照する。よって test 本体は .cpp (cl) で
# ビルドし、ファクトリ / runner の実体だけ CUDA 有無で切り替えてリンクする (exe と同じ DI 設計):
#   - CUDA 有効: pipeline_generator_factory.cu + diffusion_runner.cu + 全カーネル .cu をリンク。
#   - CUDA 無効: pipeline_generator_factory_stub.cpp + diffusion_runner_stub.cpp をリンク。
# 重み/OV アセットは存在しない (= 解決されない) 想定で、build_image_generator は実行時に
# 必ず StubGenerator にフォールバックする (NPU/CUDA/OV に依存せず CI 緑)。
# M-6: cli_generate.hpp (build_image_generator) が make_matter を呼ぶため、matter 実体を
#   リンクする。OV 有無で matter_runner(_stub) を切り替える (exe と同じ DI 設計)。
cli_matter_src = openvino_dep.found() ? 'server/matter_runner.cpp' : 'server/matter_runner_stub.cpp'
cli_scorer_src = openvino_dep.found() ? 'server/scorer_runner.cpp' : 'server/scorer_runner_stub.cpp'
if cuda_enabled
  test_cli_generate_exe = executable('test_cli_generate',
    sources             : files(['tests/test_cli_generate.cpp',
                                 'server/pipeline_generator_factory.cu',
                                 'server/diffusion_runner.cu',
                                 'server/diffusion_backend.cpp',
                                 cli_matter_src,
                                 cli_scorer_src] + diffusion_cu_sources),
    include_directories : src_inc,
    dependencies        : deps + [json_dep], # 2-6e: cli_generate.hpp が preset.hpp (json) を要する
    cpp_args            : cpp_args,
    cuda_args           : cuda_args,
  )
else
  test_cli_generate_exe = executable('test_cli_generate',
    sources             : files('tests/test_cli_generate.cpp',
                                'server/pipeline_generator_factory_stub.cpp',
                                'server/diffusion_runner_stub.cpp',
                                'server/diffusion_backend.cpp',
                                cli_matter_src,
                                cli_scorer_src),
    include_directories : src_inc,
    dependencies        : deps + [json_dep], # 2-6e: cli_generate.hpp が preset.hpp (json) を要する
    cpp_args            : cpp_args,
  )
endif
test('cli_generate', test_cli_generate_exe, timeout : 120)
