# Qwen3-TTS 的 Swift MLX 后端

[实验计划](../../docs/benchmark.md) · [命令行入口](../MLXCLI/VoiceBenchMLXCLI.swift) · [历史预筛](../../tools/mlx-swift/README.md#历史预筛结果)

`MLXBackendFactory.make` 只从本机加载权重，返回可串行复用的 `SpeechBackend`。模型、分词器及参考音在加载时准备，生成由 Swift 完成。正式计时使用 ARM64 Release 构建，避免与下载、转写及其他推理同时运行。

## 如何复跑

先按[双模型流程](../../tools/voices/README.md)准备并校验 Qwen，完成构建。以下命令从项目根目录运行，直接调用二进制不经过负载保护。每个配置使用新的运行编号，避免覆盖已有记录。每次下载新权重后可先用 `--preload-only` 单独准备分词器，并记录冷启动前是否已有 `tokenizer.json`。

```sh
export MLX_TTS_MODEL_PATH="$PWD/.local/mlxswift/models/mlx-community_Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
BIN=.build/release/voice-bench-mlx
RUN="$(date -u +%Y%m%dT%H%M%SZ)-qwen"
OUT="results/runs/$RUN"
"$BIN" --run-id "$RUN-preload" --out "$OUT/preload" --preload-only --backend-config engine=upstream

for engine in upstream fast; do
  "$BIN" --run-id "$RUN-$engine-whole" --out "$OUT/$engine-whole" \
    --phase screen --ids Z1,E1,Z4,E4,C1,A3 --warmup-ids Z1,E1,Z4 \
    --seed-group fixed --voice Vivian --backend-config "engine=$engine"
  for seconds in 0.16 0.24 0.32 0.48; do
    "$BIN" --run-id "$RUN-$engine-$seconds" --out "$OUT/$engine-$seconds" \
      --phase screen --ids Z1,E1,Z4,E4,C1,A3 --warmup-ids Z1,E1,Z4 \
      --seed-group fixed --voice Vivian --backend-config "engine=$engine" \
      --stream --streaming-interval "$seconds"
  done
done

uv run python tools/mlx-swift/check_chunks.py "$OUT"/upstream-* "$OUT"/fast-*
```

单句冷启动不要传 `--warmup-ids`。另可用 [compare.py](../../tools/bench/compare.py) 串行执行各配置。它默认选择原版和 0.32 秒分块，直接运行 CLI 时 CustomVoice 的默认值为 Fast 和 0.16 秒。

## 权重、声线与语言

默认权重为 `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit`，固定版本 `049ef77fe8816b536193c0c25f9a214d17921282`。改用本地目录时传 `--model-path`。后端从 Hugging Face 快照路径或 [fetch_variants.py](../../tools/mlx/fetch_variants.py) 生成的 `snapshot.json` 读取来源。显式的 `--model-id` 和 `--model-revision` 必须与已知来源一致。普通目录缺少版本时记为 `unknown`。

后端核对模型规模、类型、语音分词器、权重头及打包维度。4-bit 和 8-bit 指 Talker 的仿射量化层，嵌入、归一化层与语音解码器可使用其他精度。全量权重 SHA-256 在准备阶段核对，计时阶段只读取文件头和配置摘要。缺少文本分词器时会在 `.local/mlxswift/models/` 中按源路径和版本隔离符号链接，避免改写权重目录。显式指定 `--working-dir` 时避免跨权重复用，已有链接不匹配会报错。

| 模型 | 参数 | 适用范围 |
| --- | --- | --- |
| 0.6B / 1.7B CustomVoice | `--voice Vivian`，可选 `--backend-config engine=fast` 或 `engine=upstream` | 按权重中的 `spk_id` 校验预设，名称忽略大小写。可将 `--voice 'Vivian, Speak calmly.'` 作为独立风格组，提示词会进入文本嵌入，听感需单独验证 |
| 0.6B / 1.7B Base | 必须传 `ref_audio` 和 `ref_text`。默认 `engine=upstream`，可显式设 `engine=fast` | 需要有使用许可的 24 kHz 单声道参考音和准确转写。拒绝预设声线、风格覆盖及与目标相同的转写（忽略大小写、空白和标点）。两引擎均核对说话人嵌入、16 组语音码、转写与语言 ID |

默认模型的九个预设为 Vivian、Serena、Uncle_Fu、Ryan、Aiden、Ono_Anna、Sohee、Eric、Dylan。只接受 `zh-CN` 与 `en-US`。普通预设分别传 Chinese 和 English。**Eric、Dylan 会强制使用四川话和北京话的语言码，英文也受影响。** 这两组单列，查看 `voice_dialect_override` 和逐句 `codecLanguageID`。

变体示例假定本地已准备对应模型，`REF_AUDIO` 和 `REF_TEXT` 分别为参考音路径和准确转写。命令及配置会保存路径和转写，分享前应核对授权范围。

```sh
MODELS=.local/three-models/mlx
"$BIN" --run-id "$RUN-style" --out "$OUT/style" --ids Z1,E1 \
  --model-path "$MODELS/1.7B-CustomVoice-8bit" --voice 'Vivian, Speak calmly.' \
  --backend-config engine=fast
for size in 0.6B 1.7B; do
  for engine in upstream fast; do
    for stream in false true; do
      name="base-$size-$engine-$stream"
      "$BIN" --run-id "$RUN-$name" --out "$OUT/$name" --ids Z1,E4 \
        --model-path "$MODELS/$size-Base-8bit" --backend-config "engine=$engine" \
        --backend-config "ref_audio=$REF_AUDIO" --backend-config "ref_text=$REF_TEXT" \
        --seed-group fixed --backend-config temperature=0 \
        --stream "$stream" --streaming-interval 0.32
    done
  done
done
uv run python tools/mlx-swift/check_chunks.py "$OUT"/base-*
```

Base 对照组要清除 `MLX_TTS_VOICE`，复用同一参考音和转写。核对 `reference_audio_sha256`、`reference_text_sha256` 和 `reference_speech_codes_sha256`。最后一项按 `[1, 16, 帧数]` 顺序对 Int32 参考语音码计算。Fast 在加载时调用上游编码器，保留已求值的参考条件，释放完整模型并清理分配器缓存后再载入 Fast。`load_seconds` 包含两次加载，`reference_preparation_ms` 仅统计参考条件的准备时间。

Fast Base 按语言缓存含说话人嵌入的前缀。其后依次拼接参考转写、目标文本、文本 EOS、语音 BOS 和参考语音码的嵌入。流式解码先送入参考末尾至多 25 帧，丢弃这段波形。整句将全部参考帧和目标帧按每块最多 300 帧连续解码，逐帧精确裁掉参考段。两种方式都只交付目标音频。

## 采样、流式与停止条件

- 每句按 `Request.seed` 重置 MLX 全局随机数状态。固定种子用 `--seed-group fixed`，变动组用 `--seed-group variable`，指定数字用 `--seed-group explicit --seed 42`。同一时刻只运行一个请求。
- 默认 `temperature=0.9`、`top_k=50`、`top_p=1`、`min_p=0`、`repetition_penalty=1.05`、`max_tokens=8192`。温度为 0 时使用贪婪解码。原版支持 top-p、min-p，过滤后恢复 EOS。Fast 使用 Gumbel-max 和 top-k 阈值，保留阈值并列项，拒绝其他 top-p、min-p。Fast 仅在 Base 主码采样时恢复 EOS 的原始分数，是否结束仍取决于采样。跨引擎同种子不保证相同输出。
- Fast 可设 `decoder_dtype=bfloat16|float16|float32`、`compile=true|false` 和 `compile_talker=true|false`。默认 bfloat16 并开启预测器及 Talker 步进图编译。原版不接受这些参数。两者的 `cache_limit_mb` 默认 256，设 0 保留 MLX 既有上限。
- 整句在全部生成后一次交付。流式在生成过程中使用增量语音解码，尾块单独冲刷。每帧 1920 个样本，即 80 ms。块大小为 `max(1, floor(秒数 × 12.5))` 帧，0.16、0.24、0.32、0.48 秒对应 2、3、4、6 帧。只收到一个块时不计流式指标。
- 原版采用 `min(max_tokens, max(75, 6 × 原文 token 数))`。流式核对终止 token、模型报告的帧数及样本数。**原版整句接口只返回波形**，后端额外加载相同的文本分词器，按每帧样本数反推帧数并核对上限，标为 `inferred`。Base 整句裁去参考段时可能因取整多一个样本。
- Fast 从生成循环判断 EOS。每句都要在帧上限内收到 EOS，触顶无 EOS 记为失败，流式已经交付的部分音频不能计入成功。
- 固定的 `mlx-audio-swift` 版本在生成循环及整句解码内部调用 `Memory.clearCache()`，Fast 在生成期间不主动清理分配器。比较两者时应保留这个差异。

### Fast 只读权重与量化投影

Fast CustomVoice 和 Fast Base 可独立设置以下两个选项，也可同时使用 `fast_compact_prefix`。两项默认均为 `none`。可选 `cp`（残差码预测器）、`talker`（主码模型）或 `both`（两者）。`backendMetadata` 用同名字段记录范围。

- `fast_capture_weights` 让选中的编译图把只读权重作为常量，省去逐帧收集模块参数的工作。要求 `compile=true`，选中 Talker 时还要求 `compile_talker=true`。预测器的隐藏状态、首码嵌入和随机噪声，Talker 的输入、位置、旋转位置编码切片和 KV 都继续逐步传入。mlx-swift 0.33.1 的 `MLX.compile(inputs: [])` 在首次追踪时固定参数，替换权重时必须重建引擎。
- `fast_fuse_projections` 在加载时逐层合并 Q/K/V 和 gate/up，覆盖选中模型的所有前向路径，可关闭图编译单独测试。要求相应投影均为 `group_size=64` 的 4-bit 或 8-bit 仿射量化。原有打包权重、缩放值和偏移量沿输出行拼接，不重新量化。每组求值后替换旧模块。遇到未量化或不兼容的投影时加载失败。

以下诊断组固定声线、采样参数和种子，先比对逐帧 `codecCodes`、EOS 与 `pcm_sha256`。合并矩阵可能改变计算内核和浮点舍入。正式测速关闭 `trace_codes`，分别比较加载耗时与峰值、预热后首块延迟及实时率。

```sh
for capture in none both; do
  for fuse in none cp both; do
    name="graph-$capture-$fuse"
    "$BIN" --run-id "$RUN-$name" --out "$OUT/$name" --phase screen \
      --ids Z1,E1 --seed-group fixed --voice Vivian --stream --streaming-interval 0.16 \
      --backend-config engine=fast --backend-config trace_codes=true \
      --backend-config "fast_capture_weights=$capture" --backend-config "fast_fuse_projections=$fuse"
  done
done
uv run python tools/mlx-swift/check_chunks.py "$OUT"/graph-*
```

### Fast 前缀缓存

流式 Fast 可用 `--backend-config fast_steady_frames=8` 改变后续块长（1–32 个生成帧）。初始块保持 `streaming_interval`，累计至少 8 个生成帧后在完整块的边界切换，参考音不计入。可配合 `--backend-config fast_initial_frames=12` 延长小块阶段，范围为 1–64 帧。例如每次 2 帧、累计 12 帧后切到 8 帧，可避免前导静音接近 740 ms 时在起音前切换。末块交付剩余帧。默认全程相同，其他路径拒绝这个选项。检查 `tools/mlx-swift/check_chunks.py` 的分块和逐句播放模拟，首声快仍可能在切换块长时欠载。

`--backend-config fast_rope_view=true` 仅用于 Fast 的旋转位置编码对照。用带符号的正弦表和负步长视图复用两半向量，保留语音解码器原实现。默认关闭。按同声线、同量化、同种子分别比较 `trace_codes=true` 下的语音码和正常计时。不同步长可能改变 Metal 的索引成本，先看测量结果。

`--backend-config fast_compact_prefix=true` 适用于 Fast CustomVoice 和 Fast Base，默认关闭。开关只影响为每组声线、语言和指令构建前缀时的 KV 缓存。当前依赖按 256 个位置分配一页，保存切片仍会保留底层整页。开启后，短前缀按实际长度分配，长度达到 256 的前缀保留原步长。每句恢复前缀时仍创建正常步长的缓存。静态图、动态回退、语音解码和采样参数保持原样。

预建结束后查看 `backendMetadata` 的 `prefix_cache_count`、`prefix_cache_buffer_bytes` 和 `prefix_cache_payload_bytes`。后两项分别统计完整 K/V 张量容量及有效切片的字节数，均不含分配器对齐和其他模型内存。请求期间临时增加的声线不计入预建统计。普通预设通常预建中英文两组，方言预设复用同一组。比较开关时先核对同句 `pcm_sha256`、帧数和 EOS，再检查 `mlxActiveBytes`、`mlxPeakBytes` 及延迟。分配器回收池的 `mlxCacheBytes` 单独观察，释放大块内存时可暂时超过 `cache_limit_mb`。

```sh
for compact in false true; do
  uv run python tools/bench/compare.py mlx "$RUN-prefix-$compact" \
    --phase screen --ids Z1,E1 --stream --no-warmup \
    -p engine=fast -p voice=Vivian -p temperature=0 -p "fast_compact_prefix=$compact"
done
uv run python tools/mlx-swift/check_chunks.py results/three-models/bench/"$RUN"-prefix-*
```

### Fast 帧上限

只有 Fast 接受 `--backend-config fast_frame_multiplier=8`。系数必须是正整数，默认 6。建议固定权重、声线、种子、采样参数和分块间隔，以 6、8、10 分组复测。增大上限允许模型继续生成，也可能延长重复和静音。复听时需确认是否完整读完目标文本。

Fast 按角色模板内的目标 token 数计算 `max(75, fast_frame_multiplier × targetTokenCount)`，再与 `max_tokens`、Talker 剩余位置和解码器剩余位置取最小值。当前 0.6B 和 1.7B 的 CustomVoice、Base 8-bit 配置分别给 Talker 和解码器 32768 和 8000 个位置。编译步进图使用的静态 KV 缓存有 256 个位置，之后自动切换到动态缓存。

Talker 要扣除说话人、语言、指令和目标文本等预填输入。Base 还要扣除完整参考转写和参考语音码。解码器只扣实际送入的参考帧数 `decoderReferenceFrames`。例如参考转写 9 个 token、参考音 61 帧、目标 16 个 token 时，预填占用 `3 + 6 + 9 + 16 + 1 + 1 + 61 = 97`，默认倍率对应 96 帧上限。

例如 Aiden 的 C1 含 25 个目标 token，上限依次为 150、200、250。下面的循环会继续测试触顶组之后的系数，退出码记录在各组日志中。

```sh
for factor in 6 8 10; do
  uv run python tools/bench/compare.py mlx "$RUN-aiden-$factor" \
    --phase screen --ids C1 --stream --no-warmup \
    -p engine=fast -p voice=Aiden -p temperature=0 -p "fast_frame_multiplier=$factor" \
    || echo "factor=$factor failed"
done
cat Backends/MLX/FastFrameBudget.swift tools/mlx-swift/test_frame_budget.swift | swift -
```

逐句的 `chunks/*.metrics.json` 记录实际的 `targetTokenCount`、预填占用 `prefillTokens` 和上限 `frameLimit`。Fast 及原版流式观察到的 `eosTokenID` 应与配置中的 `codec_eos_token_id` 相同。触顶时会保存 `codecFrames` 和 `eos=missing`。末尾未凑满分块的帧可能尚未交付，因此失败样本的 WAV 时长不能代替生成帧数。

## 诊断和复核

`config-*.json` 的 `backendMetadata` 记录权重、量化、分词器摘要、声线、采样和参考准备耗时。`chunks/*.metrics.json` 在计时结束后写出文本 token、实际语言与说话人 ID、语音帧数、EOS 依据和 MLX 活跃、缓存与峰值字节数。峰值计数器每句重置。MLX 分配器与进程 RSS 分列。

需要与 Core AI 逐帧比对时，单独运行诊断组。Fast 的 `codecCodes` 每行是一帧 16 码。原版只有流式能取得每帧首码。两者的 `firstCodebookIDs` 均不包含终止 EOS，`chatTextTokenIDs` 为包裹角色标记后的目标文本。正式计时保持 `trace_codes=false`。

```sh
for engine in fast upstream; do
  "$BIN" --run-id "$RUN-$engine-trace" --out "$OUT/$engine-trace" --ids Z1,E1 \
    --stream --streaming-interval 0.32 --voice Vivian --backend-config "engine=$engine" \
    --backend-config temperature=0 --backend-config trace_codes=true
done
```

[check_chunks.py](../../tools/mlx-swift/check_chunks.py) 只读已有的配置、CSV、分块记录、诊断和原始 WAV。它复算种子、实际块长、首个含语音块、200 ms 缓冲、欠载和实时率，核对语言、声线、尾帧及时间顺序，逐句打印 JSON。固定配置的重复运行可比较 `pcm_sha256`。失败样句和格式矛盾会使脚本非零退出。重复块指 PCM16 字节完全相同的非静音块，`max_boundary_jump` 是接缝两侧相邻样本的最大幅值差，块号从 0 开始。这两项只帮助定位复听位置。历史记录缺少 EOS 证据时标为 `unrecorded`。
