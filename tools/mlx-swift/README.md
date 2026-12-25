# Swift 原生 MLX 后端（BackendMLX / voice-bench-mlx）

> 状态：已实现并编译通过（debug + release）。六句预筛（Vivian 整句 6/6、Ryan 整句 6/6、Vivian 原生流式 2/2）与种子复现、错误路径证据见 [`results/screen/mlx-swift/README.md`](../../results/screen/mlx-swift/README.md)。**人工听辨未进行，预筛未判定通过；正式测量未开始。** 本路线是 **Swift 原生 MLX**，正式计时不调用 Python；Python 预筛在 `results/screen/mlx/`，未改动。

## 1. 交付内容与边界

| 位置 | 内容 |
| --- | --- |
| `Backends/MLX/BackendMLX.swift` | `MLXBackendFactory.make(_:)`、`MLXSpeechBackend`、错误类型；模型校验/加载/overlay、metadata、整句与原生流式 `generate` |
| `Backends/MLXCLI/main.swift` | 可执行 `voice-bench-mlx`：参数解析、`Benchmark.execute(MLXBackendFactory.make, config:)`、backend holder、`--warmup-ids` / `--rounds` / `--preload-only`、manifest/preload 记录 |
| `tools/mlx-swift/prepare_model_overlay.sh` | 从固定 HF snapshot 创建 symlink overlay（显式可检查版；后端也会自动创建） |
| `tools/mlx-swift/README.md` | 本文件 |
| `results/screen/mlx-swift/` | 预筛产物、校验与复现证据（见该目录 README） |
| `Package.resolved` | **SwiftPM resolve 更新（未跟踪文件）**：新增 mlx-audio-swift、mlx-swift、swift-transformers 等 pin；见下。未编辑根 `Package.swift`，未改 `Sources/`、`Tests/`、`docs/`、`Resources/`（临时测试语料在 `.tmp/agents/mlx-swift/`） |
| `.local/mlxswift/models/mlx-community_Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit/` | 自动创建的模型 overlay（`tokenizer.json` 生成于此；`.local/` 被 `.gitignore` 忽略） |

未提交、未推送。未替换模型，未下载其它权重。

## 2. 构建与版本

```bash
cd /Users/henryzhuhr/project/atc-voice
swift package resolve                                  # 首次较慢：clone mlx-audio-swift、mlx-swift 及其子模块
swift build --product voice-bench-mlx                  # debug，要求通过；实测 Build complete
swift build -c release --product voice-bench-mlx       # 屏幕/正式用；首次实测 141 s，增量约 90 s
.build/debug/voice-bench-mlx --version
.build/release/voice-bench-mlx --version
```

- Swift 6.4.4（swiftlang-6.4.4.3.6），arm64-apple-macosx27.3.0；Apple M5 / 32 GiB / macOS 27.3 (26C62)。
- `mlx-audio-swift` @ `ea001a1087a813abd1d73d7267fb9f807bddb319`（根 `Package.swift` 已 pin；无 release tag）。
- `mlx-swift` 0.33.1 @ `4838dd67987ffb10bfa75005cdf5f8766171d3e8`；其 Cmlx 以 `MLX_VERSION=0.32.0` 编译。
- 依赖 pin：eventsource 1.6.1、swift-argument-parser 1.8.2、swift-asn1 1.8.1、swift-collections 1.7.8、swift-crypto 4.5.2、swift-huggingface 1.0.2、swift-jinja 3.4.0、swift-numerics 1.1.1、swift-transformers 1.4.0、yyjson 0.13.0、zstd 1.6.0（完整见 `Package.resolved` 与 `results/screen/mlx-swift/environment.txt`）。
- 首次 `swift package resolve` 会 clone `Neywa-Labs/mlx-audio-swift` 并初始化 `mlx-swift` 子模块（mlx-c 等），耗时数分钟；之后缓存复用。构建与其它组共享 `.build`，SwiftPM 会串行化；**正式计时前不要并行构建/下载/校准**。
- 运行依赖：模型本地文件仅需 HF 缓存与 overlay；推理不联网。已验证 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1` 下可加载并逐字节复现 Z1。

## 3. 模型与 overlay（不重复下载、不改 HF 缓存）

- checkpoint：`mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` @ revision `049ef77fe8816b536193c0c25f9a214d17921282`，snapshot：
  `~/.cache/huggingface/hub/models--mlx-community--Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit/snapshots/049ef77fe8816b536193c0c25f9a214d17921282`。
- 后端默认按上述固定路径定位本地 snapshot（`--model-path` 可覆盖；`--model-revision` 可覆盖；不会按 repo id 下载，路径不存在即报错）。加载调用 `TTS.loadModel(modelRepo: <local dir>)`（`TTSModel.localModelDirectory` 识别本地目录）。
- **overlay 原因**：上游 `Qwen3TTSModel.fromModelDirectory` 若发现模型目录没有 `tokenizer.json`，会用 `vocab.json` + `merges.txt` 生成它并写入模型目录。直接加载 HF snapshot 会污染共享缓存（且可能改变 Python 预筛复跑时的分词路径），因此后端自动创建 symlink overlay：
  - 源文件（`config.json`、`model.safetensors`、`speech_tokenizer/*` 等）以 symlink 指向 snapshot / blobs，字节不变；目录（`speech_tokenizer`）镜像为真实目录 + 文件 symlink（整个目录 symlink 会触发上游 Foundation `ENOTDIR`）。
  - `tokenizer.json`（4,762,740 bytes，SHA256 `b331f6f4…`）只生成于 `.local/mlxswift/models/mlx-community_Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit/`。
  - 已验证 HF snapshot 仍无 `tokenizer.json`，权重/config SHA256 与 Python 预筛记录一致（见 `environment.txt`）。
- 显式准备/重建 overlay：`tools/mlx-swift/prepare_model_overlay.sh`（可带自定义目录参数）。后端首次加载若发现 overlay 缺失也会自动创建。
- `--working-dir <dir>` 可指定 overlay/工作目录；`--model-path <dir>` 可换本地模型目录（需配合 `--model-id`/`--model-revision` 保持记录准确）。**不要用其它版本的 checkpoint 做同配置对比。**

## 4. 运行方式

### 4.1 CLI 与输出

`voice-bench-mlx` 只跑 `MLXBackendFactory`，核心调用：

```swift
Benchmark.execute(MLXBackendFactory.make, config: config)   // 经 BackendHolder 复用实例
```

- 运行参数与 `voice-bench run` 对齐：`--config --run-id --config-id --out --corpus --phase --round --attempt --seed-group --seed --stream --timeout --load-condition --ids --backend-config k=v`；`--backend-config` 同时接受 `k=v` 形式与可重复形式。未知参数/位置参数会报错（避免静默忽略）。
- MLX 快捷参数（等价 `--backend-config`）：`--model-path --model-id --model-revision --working-dir --voice --streaming-interval`。
- 其它 backend-config 键：`temperature`(0.9)、`top_p`(1.0)、`top_k`(50)、`repetition_penalty`(1.05)、`min_p`(0.0)、`max_tokens`(8192)。
- 默认：`backendName=mlx-swift`（config 里写 `mlx` 也接受并归一；其它 backend 报错）、`model_id` 如 §3、`voice=Vivian`、`streaming_interval=0.32`、`out=results/runs/<run-id>`、`phase=formal`、`timeout=60`。
- `--stream false` / `--stream` 均可显式控制；`--config` 的字段先加载，CLI 参数覆盖；`--backend-config` 覆盖快捷参数与 config 文件中的 `backendConfig`。
- **stdout**：仅输出机器可读 JSON（单 run 的旧式行为改为统一的 `PipelineManifest`，见 §4.3）。MLXAudioTTS 的 `print` 诊断（如 `Loaded Qwen3-TTS model`、speaker 日志）与加载/逐句日志全部经 fd 重定向到 **stderr**，不会污染 stdout。
- **exit code**：0 = 全部正式轮成功；1 = 运行失败或任一正式句非 `ok`；2 = 参数/配置错误。warmup 不计入 manifest 的 `attempted/ok/failed`；warmup 失败时 `Benchmark.execute` 抛错 → exit 1。
- `--help`、`--version` 只打印本地信息；`--version` 含 package/mlx-swift pin、默认模型与 toolchain。

### 4.2 正式流水线：`--warmup-ids`、`--rounds`、`--preload-only`

`Benchmark.execute` 每调用一次都会调用其 factory。CLI 用一个进程内的 `BackendHolder`（`@unchecked Sendable` + NSLock）缓存**第一次** `MLXBackendFactory.make` 返回的 `any SpeechBackend`；后续 warmup / 各 round 的 factory 调用直接返回同一实例，不重新加载。`pipeline-manifest.json` 的 `factoryCalls` / `backendLoads` / `backendInstanceReused` 记录实际次数（屏幕 checks 中为 `3 / 1 / true`）。

- `--warmup-ids Z2,E2`：在实际正式轮之前，同进程、同一已加载 backend，先跑一次 `phase=warmup`（`--ids` 换成 warmup 列表），写入**同一个 `--out`**：
  - 文件：`audio/<id>-r0-a0.wav`、`chunks/<id>-r0-a0.jsonl`、`config-warmup-r0-a0.json`、`summary-warmup-r0-a0.json`、`sentences.csv` 中 `phase=warmup` 行（`attempt=0`）。
  - 不进入正式汇总/`attempted`；`--attempt 0` 与 warmup 归档命名冲突，CLI 直接报参数错误。
  - warmup 与正式轮使用相同 `--stream`、`--seed-group`、`--timeout`、`--load-condition`、`--voice`、backend config；seed 按 `StableSeed` 对该 id 派生（与正式同 id 相同；这是 fixed 组的预期行为）。
- `--rounds N`：同进程依次跑 `round=0..N-1`，每个 round 独立 `Benchmark.execute`：各自 `config-<phase>-r<round>-a<attempt>.json`、`summary-<phase>-r<round>-a<attempt>.json`、`audio/<id>-r<round>-a<attempt>.wav`、`chunks/<id>-r<round>-a<attempt>.jsonl`；`sentences.csv` 追加（先 warmup 行，再 round 0/1/…）；`--round` 被忽略（由 `--rounds` 决定）；不传 `--rounds` 时只跑 `config.round` 的单个 round。
- `--preload-only`：通过 holder 调一次 factory 加载模型，**不生成音频**、不写 `sentences.csv`；写 `preload-<phase>-r<round>-a<attempt>.json` 到 `--out` 并打印 `PreloadRecord` 到 stdout，exit 0。记录 `firstLoadMs`（factory 墙钟）、`factoryElapsedMs`、`cliStartToLoadDoneMs`（从 `main` 入口计）、`loadSecondsFromMetadata`、完整 `backendMetadata`、`commandLine`。适合外部 `/usr/bin/time -l` 冷启动计时。
- 同一 `--out` 只应用于一次流水线运行；重复使用会追加 CSV、config 冲突时加时间戳后缀。正式/屏幕请用新目录。

示例（正式/预热/多轮；实际环次与 ids 按 lead 的正式协议定）：

```bash
BIN=.build/release/voice-bench-mlx
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-vivian-formal"
OUT="results/runs/$RUN_ID"

# 1) 冷启动加载外部计时（新进程；重复 3 次取中位；安静环境）
/usr/bin/time -l "$BIN" --preload-only --out "results/runs/$RUN_ID-preload-1" --phase cold --attempt 1
cat "results/runs/$RUN_ID-preload-1/preload-cold-r0-a1.json"

# 2) 正式批次：warmup + 3 rounds，同一进程/同一 backend 实例，同一输出目录
"$BIN" --run-id "$RUN_ID" --out "$OUT" --phase formal --attempt 1 --seed-group fixed \
  --ids Z1,E1,Z4,E4,C1,A3 --warmup-ids Z1,E1 --rounds 3 --timeout 180 --voice Vivian
# 不传 --ids 即整份 20 句语料；正式正式测量请按 docs/benchmark.md 固定语料/交替轮与安静环境执行。
```

### 4.3 输出文件与 JSON

每次 `Benchmark.execute`（共享层，未改）写出：

```
<out>/sentences.csv                              # 追加；逐句 RunRecord
<out>/config-<phase>-r<round>-a<attempt>.json    # ConfigSnapshot：config、backendMetadata、startedAt、commandLine、OS/CPU/memory
<out>/audio/<id>-r<round>-a<attempt>.wav         # 仅非空输出；24 kHz 单声道 16-bit PCM
<out>/chunks/<id>-r<round>-a<attempt>.jsonl      # 非空块：index/arrivalMs/samples/sampleRate/cumulativeSamples
<out>/summary-<phase>-r<round>-a<attempt>.json   # GroupSummary（RunSummary）
```

CLI 额外写出 `<out>/pipeline-manifest.json` 并把同一 JSON 打印到 stdout：

```json
{
  "schema": "atc-voice.mlx-swift.manifest.v1",
  "runID": "...", "configID": "default", "backend": "mlx-swift", "outputDir": "...",
  "stream": false, "seedGroup": "fixed", "roundsRequested": [0, 1, 2],
  "warmupRequestedIDs": ["Z1", "E1"], "warmup": { "RunSummary…": "..." },
  "rounds": [{ "RunSummary…": "..." }],
  "attempted": 18, "ok": 18, "failed": 0,          // 仅正式轮；warmup 不计
  "firstLoadMs": 244.3, "loadSecondsFromMetadata": 0.241,
  "factoryCalls": 4, "backendLoads": 1, "backendInstanceReused": true,
  "startedAt": "...", "finishedAt": "...", "totalWallMs": 12345.6, "commandLine": ["..."]
}
```

`--preload-only` 的 `PreloadRecord`：`schema=atc-voice.mlx-swift.preload.v1`、`runID/configID/backend/outputDir/startedAt/finishedAt`、`firstLoadMs`、`factoryElapsedMs`、`cliStartToLoadDoneMs`、`loadSecondsFromMetadata`、`backendMetadata`、`commandLine`。

`run.log`/`stderr` 中的诊断行：`[mlx-swift] loaded model in Xs ...`、`[mlx-swift-cli] factory call #N ...`、逐句 `[mlx-swift] id=... stream=... lang=zh-CN->Chinese seed=... voice=... samples=... duration_s=... generate_ms=... mlx_peak_memory_mb=...`（流式另有 chunks/tokens/first_chunk_ms/info）。`generate_ms` 是适配层内部诊断（含 emit 前的工作），**不是**正式指标；正式指标用 `sentences.csv` 的 `total_ms`。

## 5. 后端实现要点与契约

### 5.1 模型加载与计时分离

- `MLXBackendFactory.make(_:)` **只加载**：定位 snapshot → 校验 config/声线 → 建/补 overlay → `TTS.loadModel(modelRepo:)` → 读 `model.sampleRate` → 组装 metadata。**不做 warmup 生成**；不把加载计入 `generate`。
- `MLXSpeechBackend.generate` 不再加载模型；`Benchmark.execute` 在 factory 返回后才开始逐句计时，因此 `total_ms` 不含加载。加载耗时写入 metadata `load_seconds` 并打到 stderr；CLI holder/manifest 另有 `firstLoadMs`；CLI `--preload-only` 可独立测加载。
- 模型实例声明 `@unchecked Sendable`，**一次只应串行调用一个请求**（上游 `Qwen3TTSModel` 不保证并发安全）。`Benchmark.execute` 串行；不要并发调用同一 backend。

### 5.2 音频/采样率/流式语义（已在 pinned 源码核对）

- 上游 `SpeechGenerationModel`：`sampleRate`、`generate(...) -> MaterializedArray`、`generateStream(...) -> AsyncThrowingStream<AudioGeneration, Error>`。`AudioGeneration` 实际 case：`.token(Int)` / `.info(AudioGenerationInfo)` / `.audio(MaterializedArray)` / `.progress(Double)`。`.audio` 文档明确为“incremental, already-materialized snapshots; concatenate repeated values for the complete waveform”，即**增量而非累计**；`.token`/`.info`/`.progress` 不出音频。
- 整句（`Request.stream == false`）：`model.generate(text:voice:refAudio:nil,refText:nil,language:generationParameters:)`；返回后校验 shape（接受 `[T]` 或 `[1,T]`，拒绝多声道/批量；finite；非空），**一次性 `emit(samples, sampleRate)`**。当前 `sampleRate=24000`，单声道；metadata `sample_rate_verified=true`、`channels=1`。
- 流式（`Request.stream == true`）：`model.generateStream(..., streamingInterval: 0.32)`；逐事件读取，每个非空 `.audio` 立即 `emit`；空块丢弃。没有累计/重复（见 `results/screen/mlx-swift/README.md` §3 的块验证）。返回空流/仅 token/info → 抛 `emptyAudio`。块采样率恒为 24000。
- `streamingInterval` 0.32 → 上游 `streamingChunkSize = max(1, Int(interval * 12.5)) = 4` tokens；每 token 解码 1920 样本（0.08 s）；常规块 7680 样本，末块不足 4 tokens 时为余数（Z1 14×7680+1920；E1 21×7680+5760）。metadata 记录 `streaming_interval_seconds=0.320`、`streaming_chunk_tokens=4` 与说明。
- 流式与整句对同句、同 seed 的样本总数相同（Z1 109440、E1 167040），但 WAV 不逐字节相同（上游流式/整句解码数值路径不同，最大样本差 71/32768）；**不是重复或缺失**。
- **流式输出还受块边界影响**：`streamingInterval` 决定每块解码的 token 数；开发期 Float 0.32 被截断成 3 tokens/块（19 块）的 debug run 与当前 4 tokens/块（15 块）的 run 样本数相同但字节不同。固定 interval 后跨进程字节一致（`checks/seed-repeat-stream-z1`）。对比/正式计时必须固定 `streaming_interval`；metadata 记录 `streaming_interval_seconds` 与 `streaming_chunk_tokens`。
- 错误：加载失败/不支持 voice → factory 抛错（`MLXBackendError`）；不支持 language/空文本/空音频/非法 shape/non-finite/生成异常 → `generate` 抛错，由 `Benchmark.execute` 记录为 `status=error` 或 `timeout`。不静默回退。

### 5.3 声线与语言校验

- `voice` 默认 `Vivian`。启动时读 checkpoint `talker_config.spk_id`（9 个声线：aiden、dylan、eric、ono_anna、ryan、serena、sohee、uncle_fu、vivian），按逗号前 speaker 小写匹配；不在表内立即抛 `unsupportedVoice`（`supported` 列表在错误里），**不加载、不回退**。`voice` 可为 `"Speaker"` 或 `"Speaker, instruction"`（CustomVoice instruct；本次预筛未用）。metadata 记录 `voice`、`voice_prompt`、`voice_speaker_id`、`voices_supported`。
- `language` 不由后端自动探测：`Request.lang` 映射 `zh-CN -> Chinese`、`en-US -> English`（仅这两个；否则 `unsupportedLanguage`）。再校验 checkpoint `talker_config.codec_language_id` 是否存在该语言，缺失也报错。传入上游的即 `"Chinese"`/`"English"` 字符串（上游内部 lower 后映射，`Chinese=2055`、`English=2050`）。**没有 `auto` 回退**；Python 预筛的逐句语言规则（CJK→Chinese）与这六句的 `Request.lang` 结果一致。metadata 记录映射与 checkpoint 支持列表。
- 空文本/空输出报错；`text` 仅做非空检查后原样传给上游（不做额外文本规范化，保持与 harness 输入一致）。

### 5.4 生成参数与 `max_tokens` 上限（重要）

- 显式传入 `GenerateParameters(maxTokens: 8192, temperature: 0.9, topP: 1.0, topK: 50, minP: 0.0, repetitionPenalty: 1.05, seed: request.seed)`；与 Python 预筛 0.9/1.0/50/1.05/8192 对齐。模型默认（`defaultGenerationParameters`）是 `maxTokens=4096, topK=0`，未采用；metadata 同时记录两者。
- **上游 `Qwen3TTS.generateVoiceDesign` 内部**：`effectiveMaxTokens = min(maxTokens, max(75, tokenizer.encode(text).count * 6))`。所以 8192 只是请求上限，句子的有效上限由 prompt token 数决定（未知，未单独记录）；实际生成 57–100 tokens（远未触顶）。metadata `generation_max_tokens_note` 注明；若将来要严格固定 `maxTokens`，需要改上游或换 API，本适配层未改 `.build/checkouts`。
- `repetition_penalty` 只作用于 first codebook token（上游 `sampleToken` 的 `generatedTokens` 仅 first-codebook tokens；code predictor 的其他 codebook 不应用 penalty）——与 Python 预筛记录的差异一致；`subtalker_*` 参数未走本路径。未声称与 Python 完全一致。
- `streaming_interval` 仅流式生效；`min_p` 默认 0。

### 5.5 种子机制（逐请求、不同 round 可复现）

- 上游 `GenerateParameters.seed` 在 pinned `Qwen3TTS` 路径中**未被使用**：`resolveVoiceDesignGenerationSettings` 忽略 seed，`sampleToken` 调 `categorical(filteredLogits / temperature)`（无 key），消费 MLX 隐式全局随机状态（`MLXRandom.resolve` → `globalState.next()`，见 mlx-swift 0.33.1 `Random.swift`/`State.swift`）。
- 适配层在**每个请求**开始、调用 `generate`/`generateStream` 之前调用 `MLXRandom.seed(request.seed)`（同时仍把 `seed` 放进 `GenerateParameters` 以备上游未来使用）。`Benchmark.execute` 串行执行，流式 producer task 的采样也消费同一全局 `globalState`，故 seed 生效；**不要并发调用同一 backend**。
- `Request.seed` 由 harness 的 `StableSeed` 给出（fixed 组 = `SHA256("corpus-v1|" + sampleID)` 前 64 位）；它与 Python 预筛的 `20261225+行号` 不同。`fixed` 组跨 round 种子不变；`variable` 组按 `round|sampleID` 派生。
- 实测（字节级）：同进程 pipeline 的 Z1 round0 = round1 = 主 run；离线独立进程 replay Z1（整句与流式）与主 run 字节相同（`checks/seed-repeat-*/check.json`）。流式块到达时间随调度变化（首块 149.7 vs 263.9 ms），但音频字节一致。仅验证这些句子/模式，不是全硬件/全句保证。

### 5.6 metadata（写入每个 run 的 `config-*.json` 与 `--preload-only`）

除常规字段外包含（均为字符串）：`backend=mlx-swift`、`runtime`、`implementation`、`model_id`、`model_revision`、`model_revision_source`、`model_path`（overlay/工作目录）、`source_model_dir`（HF snapshot）、`model_overlay`/`model_overlay_created_this_load`/`model_overlay_note`、`model_license`、`quantization`/`quantization_bits`/`quantization_group_size`、`tts_model_type`/`tts_model_size`、`voice`/`voice_prompt`/`voice_speaker_id`/`voice_instruction`/`voices_supported`、`sample_rate`/`expected_sample_rate`/`sample_rate_verified`、`channels`、`audio_format`、`streaming`/`streaming_interval_seconds`/`streaming_chunk_tokens`/`streaming_chunk_note`/`streaming_event_semantics`/`streaming_policy`/`empty_chunk_policy`、`language`/`language_source`/`language_validation`/`languages_supported_by_checkpoint`、`generation_parameters` 与逐项值、`generation_max_tokens_note`、`model_default_generation_parameters`、`generation_parameters_explicit`、`generation_config_from_checkpoint`、`seed_mechanism`/`seed_reset_per_request`/`seed_note`/`seed_harness_note`、`instruct`、`warmup_in_backend=none`、`load_seconds`/`load_is_excluded_from_generate_timing`、`model_config_sha256`/`model_generation_config_sha256`/`model_speech_tokenizer_config_sha256`、`package`/`package_repository`/`package_revision`/`package_note`、`mlx_swift_version`/`mlx_swift_revision`/`mlx_core_version`、`mlx_default_device=gpu`（`Device.defaultDevice().deviceType`，未逐算子归因）、`toolchain`、`os`、`host_arch`、`not_verified`、`prescreen_parity`。

`RunRecord.backend` 取 metadata `backend` → `mlx-swift`；`voice` = `Vivian`/`Ryan`；`model_revision` = pinned revision。`RunRecord.lang` 仍是语料 `zh-CN`/`en-US`；实际传给上游的 language 在 metadata 映射、`run.log` 逐句输出与 `config-*.json` 中可见。

## 6. 屏幕结果摘要（完整表见 results README）

- Vivian 整句 6/6：4.56–8.00 s 音频，total_ms 1.593–2.841 s，RTF 0.345–0.401；逐句 total_ms 合计 13.299 s（音频 36.96 s）；RSS ≈1990–1992 MB；MLX 峰值 4519–5304 MB；加载 0.322 s。
- Vivian 流式 Z1/E1：15 / 22 块，原始首块 263.9 / 121.6 ms，首个含语音块 375.4 / 235.3 ms，缓冲就绪 486.5 / 235.3 ms，欠载 0 / 0，total 1981.0 / 2582.4 ms，RTF 0.434 / 0.371。
- Ryan 整句 6/6：5.36–9.36 s 音频，total_ms 1.821–3.417 s，RTF 0.340–0.380；合计 15.481 s（音频 42.80 s）；RSS ≈1874–1990 MB。
- 全部 14 条 screen WAV：24 kHz / 1 ch / Int16，帧数=CSV samples，无削波；流式块和=帧数、率=24000。`checks/audio-validation.json`、`checks/wav-sha256.txt`。
- 与 Python 预筛（Vivian，mlx-audio 0.6.13）：同 6 句时长 36.96 s vs 39.12 s、墙钟 13.299 s vs 12.241 s（+8.6%）；token/样本数不同，**不是逐样本复现**；Swift 版是独立移植实现，读音/听感必须人工复核。详见 results README §7。
- 加载/预载（仅诊断）：`--preload-only` release 三次 `firstLoadMs` 241.6 / 243.4 / 247.1 ms，`/usr/bin/time -l real` 0.26 / 0.27 / 0.27 s（热缓存，不是正式冷启动）；`tokenizer.json` 首次生成时加载 1.138 s（debug 冒烟）。
- **这些均为预筛/屏幕信息，不是正式成绩；人工听辨 `not_performed`，`passed: false`。** 目标 RTF < 0.30、RSS < 1.5 GiB 等正式门槛本窗口未按正式口径评估。

## 7. 已做/未做与风险

已做：
- debug + release 编译通过；`--help`/`--version`；`--config <json>` 解析与 `backendName=mlx` 归一（用缺失模型路径做无加载核对，backendConfig 生效）；`--preload-only` 三次；Vivian 六句整句、Z1/E1 流式、Ryan 六句整句；同进程 warmup+2 rounds 的 backend 复用与 seed 复现；离线跨进程整句/流式 seed replay；无效 voice、不支持 language、模型路径缺失的错误路径；WAV/块/采样率/削波机器校验；`environment.txt`（版本/host/权重 SHA256/overlay tokenizer hash）。
- 代码审阅确认：本地目录加载、`.audio` 增量语义、`GenerateParameters.seed` 未被上游使用、`max_tokens` 内部上限、`streamingChunkSize` 公式、stderr/stdout 分离、HF snapshot 未被修改。

未做/限制：
- **未人工听辨、未用 ASR**；不能判定可懂度、关键字段、同声线中英一致性、是否通过预筛。
- **未跑正式测量**（cold 3 次、warmup 丢弃、formal 20 句/固定 6 句、alternating、sustained、100/500 句长跑、渲染竞争）；本次屏幕运行时有其他组并行构建/下载，墙钟不作正式成绩。
- 未做逐算子 Metal/ANE 归属；仅记录 `Device.defaultDevice()=gpu` 与 MLX 峰值日志；未实现 MLX allocator 内存上限/缓存控制实验。
- 未对 `variable` 种子组、`explicit` 种子、`voice instruction`、`stream=false` 外其它间隔做验证；`streaming_interval` 可通过 `--backend-config streaming_interval=` 改，改后需重验块大小。
- 未改上游代码（`.build/checkouts` 只读使用）；若上游 `max_tokens` 上限、流式解码或 tokenizer.json 生成在升级后变化，需要重新验证并重测；依赖 pinned revision，不要浮动升级后直接比较。
- 模型 overlay 绝对 symlink 指向当前用户 HF 缓存；换机器/换缓存需删 `.local/mlxswift/models/...` 重建（或跑 `prepare_model_overlay.sh`）。`.local/` 被忽略，不可作为长期唯一权重来源。
- Swift 实现的输出与 Python 预筛并非逐字节/逐 token 相同；同 seed 跨实现不可比（种子数值与采样算法均不同）。不要用本窗口的 Swift 数据直接替换 Python 预筛结论。
- 首次构建耗时较长（Cmlx C++/Metal 编译）；与其它组共享 `.build` 会串行/等待；正式计时前应完成构建并保持安静。

## 8. 复现命令（本次屏幕实际使用的命令）

```bash
cd /Users/henryzhuhr/project/atc-voice
swift build -c release --product voice-bench-mlx
BIN=.build/release/voice-bench-mlx
VOICE=Vivian; IDS=Z1,E1,Z4,E4,C1,A3

# 时间戳 run-id 自定；以下为本次实际 run-id
$BIN --run-id 20261224T163912Z-vivian-whole --out results/screen/mlx-swift/20261224T163912Z-vivian-whole \
  --phase screen --round 0 --attempt 1 --seed-group fixed --ids Z1,E1,Z4,E4,C1,A3 \
  --timeout 180 --voice Vivian > .../stdout.json 2> .../run.log

$BIN --run-id 20261224T163931Z-vivian-stream --out results/screen/mlx-swift/20261224T163931Z-vivian-stream \
  --phase screen --round 0 --attempt 1 --seed-group fixed --ids Z1,E1 --stream \
  --timeout 180 --voice Vivian > .../stdout.json 2> .../run.log

$BIN --run-id 20261224T163941Z-ryan-whole --out results/screen/mlx-swift/20261224T163941Z-ryan-whole \
  --phase screen --round 0 --attempt 1 --seed-group fixed --ids Z1,E1,Z4,E4,C1,A3 \
  --timeout 180 --voice Ryan > .../stdout.json 2> .../run.log

# 同进程 warmup + 多轮复用 + seed 复现
$BIN --run-id pipeline-warmup-rounds --out results/screen/mlx-swift/checks/pipeline-warmup-rounds \
  --phase screen --attempt 1 --seed-group fixed --ids Z1 --warmup-ids Z2 --rounds 2 --timeout 180 --voice Vivian

# 离线跨进程 seed replay
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
$BIN --run-id seed-repeat-offline-z1 --out results/screen/mlx-swift/checks/seed-repeat-offline-z1 \
  --phase check --round 3 --attempt 1 --seed-group fixed --ids Z1 --timeout 180 --voice Vivian
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
$BIN --run-id seed-repeat-stream-z1 --out results/screen/mlx-swift/checks/seed-repeat-stream-z1 \
  --phase check --round 3 --attempt 1 --seed-group fixed --ids Z1 --stream --timeout 180 --voice Vivian

# 错误路径（详见结果 README §8）
$BIN --run-id invalid-voice --out results/screen/mlx-swift/checks/invalid-voice --phase check --ids Z1 --voice Nobody --timeout 60
$BIN --run-id unsupported-language --out results/screen/mlx-swift/checks/unsupported-language --phase check \
  --corpus .tmp/agents/mlx-swift/corpus-invalid-lang.json --ids Z1 --voice Vivian --timeout 60
$BIN --run-id missing-model --out results/screen/mlx-swift/checks/missing-model --phase check --ids Z1 \
  --model-path .tmp/agents/mlx-swift/does-not-exist --timeout 60

# 预载（冷启动外部计时用）
for i in 1 2 3; do /usr/bin/time -l $BIN --preload-only --out results/screen/mlx-swift/checks/preload-release-$i --attempt $i; done
```

> 本次屏幕 run 目录内另有 `stdout.json`/`run.log`；复跑时请用新的 `--run-id/--out`，避免追加旧 CSV/覆盖同名音频。
