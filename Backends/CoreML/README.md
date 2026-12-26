# Core ML / TTSKit 后端（`Backends/CoreML` + `Backends/CoreMLCLI`）

Core ML / ANE 路线的 Swift 后端正交适配：用 [TTSKit](https://github.com/argmaxinc/argmax-oss-swift) 在本机加载
`argmaxinc/ttskit-coreml` 的 Qwen3-TTS 0.6B custom-voice 预编译 Core ML 权重，按 `Sources/VoiceBench` 的
`SpeechBackend` 契约输出原生 24 kHz 单声道 PCM。六句预筛已跑通；**尚未人工听辨，不写“通过”**；
1.7B、ANE 执行轨迹、正式 100/500 句长跑均未做。

> 状态、数值与证据以本目录 + `results/screen/coreml/` 为准。`results/` 被 `.gitignore` 忽略，属于运行产物；
> 本 README 与 `tools/coreml/` 是随源码保留的说明与复算脚本。

## 1. 代码结构

| 文件 | 作用 |
| --- | --- |
| `Backends/CoreML/CoreMLBackendConfig.swift` | `--backend-config` 解析与严格校验、计算单元/解码器模式枚举、语言映射、`CoreMLBackendError` |
| `Backends/CoreML/TTSKitRuntime.swift` | `RequestSeededTTSKit`（override `TTSKit.createTask` 让 `Request.seed` 逐请求生效）、`AsyncMutex`（串行化 generate） |
| `Backends/CoreML/CoreMLCodecTrace.swift` | 记录 codec-0 末次采样，核对解码帧数与 EOS |
| `Backends/CoreML/CoreMLModelStore.swift` | `--download-only`：TTSKit 下载权重 + 下载 Qwen tokenizer、revision marker、逐文件大小/SHA-256 回执、本地缓存校验（不联网） |
| `Backends/CoreML/BackendCoreML.swift` | `CoreMLBackendFactory.make/download`、`CoreMLSpeechBackend`（stream=false/true 两条 emit 路径、流式摘要校验）、metadata |
| `Backends/CoreMLCLI/main.swift` | 可执行入口 `voice-bench-coreml`：`run`（调用 `Benchmark.execute(CoreMLBackendFactory.make, config:)`；`--warmup-ids`/`--rounds` 经 `BackendHolder` 复用同一 backend）、`--download-only`、`--preload-only`、`seedcheck`、`summarize` |
| `tools/coreml/verify_manifest.py` | 核对 manifest 与本地文件，可选 `--check-hf` 对照 HF 该 revision 的 LFS SHA-256 / git blob SHA-1 |
| `tools/coreml/summarize_screen.py` | 从 harness 产物生成逐句 Markdown 摘要（不改运行结果） |

未改根 `Package.swift`、`Sources/VoiceBench`、`Sources/VoiceCLI`、`Tests`。仅依赖根 `Package.swift` 已声明的
`BackendCoreML`（path `Backends/CoreML`）与 `voice-bench-coreml`（path `Backends/CoreMLCLI`）target，以及 local dependency
`.local/coreml/argmax-oss-swift` 的 `TTSKit` product。

## 2. 固定版本与来源

| 项 | 值 |
| --- | --- |
| 分支 | `feature/tts-benchmark`（未提交/未推送） |
| TTSKit 源码 | `.local/coreml/argmax-oss-swift`，`argmaxinc/argmax-oss-swift` revision `65e902c3126d23ee1c0bfe1bbecea5216b108a68`（short `65e902c`） |
| 模型仓库 | `argmaxinc/ttskit-coreml`，默认固定 revision `065712357592bc0d194cf7cd91852c5cde3eb1b8`（2026-12-25 解析自 `main`） |
| 模型变体 | `qwen3_tts/12hz-0.6b-customvoice`（`model=0.6b`，TTSKit `TTSModelVariant.qwen3TTS_0_6b`） |
| 组件与精度 | `text_projector` W8A16；`code_embedder` W16A16；`multi_code_embedder` W16A16；`code_decoder` W8A16-stateful；`multi_code_decoder` W8A16-multifunction；`speech_decoder` W8A16-multifunction |
| Tokenizer | `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`（TTKit 0.6B/1.7B 共用）；文件 `config.json`、`tokenizer_config.json`、`tokenizer.json`；**不从 `ttskit-coreml` 仓库获取**（该仓库不含 tokenizer 文件） |
| 运行时 | TTSKit / Core ML；macOS 27.3（Build 26C62），Apple M5 arm64，Apple Swift 6.4.4（swiftlang-6.4.4.3.6）；本机 32 GB 统一内存 |
| 权重许可 | `argmax-oss-swift` 源码为 MIT（`LICENSE`）；`argmaxinc/ttskit-coreml` 的 HF 模型卡**未声明 license**（API `cardData.license` 为空）。是否可用于本项目需 lead 单独确认，本目录只记录事实，不代替许可结论。 |

> 平台备注：根 `Package.swift` 的平台声明保持 `.macOS(.v14)` 未改；TTSKit 的 multifunction 资产在其源码注释中要求
> macOS 15+/iOS 18+（`#available(macOS 15.0, ...)` 路径）。因此**实际可运行下限是 macOS 15**，本次只在 macOS 27.3 验证。
> 若 lead 要收紧平台声明，可在根 `Package.swift` 改为 `.macOS(.v15)`；本工作流未改。

## 3. 构建与命令

```sh
# 构建（debug 验证；正式/预筛计时建议 release）
swift build --product voice-bench-coreml
swift build -c release --product voice-bench-coreml
BIN="$(swift build -c release --show-bin-path)/voice-bench-coreml"   # 本机为 .build/out/Products/Release/voice-bench-coreml
```

### 3.1 模型下载（与计时分开，`--download-only`）

```sh
"$BIN" --download-only \
  --backend-config model=0.6b \
  --manifest results/screen/coreml/model-manifest-0.6b.json
```

- TTSKit 的 `TTSKit.download(config:)` 负责 `argmaxinc/ttskit-coreml` 的 0.6B 六个组件（40 个文件，约 1.226 GiB）；
  并额外下载 3 个 Qwen tokenizer 文件到本地。
- 缓存位置（`download_base` 默认 `.local/coreml/models`，相对当前工作目录解析为绝对路径）：
  - 权重：`<download_base>/models/argmaxinc/ttskit-coreml/qwen3_tts/...`（TTSKit 自带的 Hub 缓存布局**没有**
    `snapshots/<sha>` 目录，文件直接落在 repo 目录下）。
  - tokenizer：`<download_base>/tokenizer/qwen3-0.6b/`（`tokenizer_folder` 可覆盖）。
  - 版本标记：`<download_base>/models/argmaxinc/ttskit-coreml/.ttskit-download.json` 与
    `<download_base>/tokenizer/qwen3-0.6b/.ttskit-tokenizer.json`。
- 回执/manifest（stdout JSON + `--manifest` 文件）：revision、每个文件大小与 SHA-256、文件数、总字节数、
  `model_manifest_sha256`、下载耗时、缓存是否已存在、host 信息。
- 模型仓库的 HF 缓存目录不带 revision，所以适配层用 marker 防混用：`make` 时若 marker 的 revision 与
  `download_revision` 不一致、或该 variant 未安装、或 marker/组件缺失，会**显式报错**并提示重跑 `--download-only`
  或换 `download_base`；不会把旧权重标成新 revision，也不会自动改用别的模型。
- 下载前会检查同目录已有 marker：若已安装的 revision 与请求不同则拒绝覆盖/改标（保护另一配置的缓存）。
- 下载失败：TTSKit/TLS 失败最多重试 5 次（退避 3/6/9/12 秒），tokenizer 文件每个重试 5 次；最终失败以
  `CoreMLBackendError[download_failed]` 退出码 1 报错。失败不写 manifest/marker。
- 校验：`python3 tools/coreml/verify_manifest.py --manifest <manifest> [--check-hf]`。
  不带 `--check-hf` 只核对本地大小/SHA-256 与 manifest 摘要；带 `--check-hf` 还会拉 HF API tree 核对
  该 revision 的 LFS `sha256` 或 git blob SHA-1，并检查 manifest 恰好覆盖该 variant 的全部文件。

### 3.2 预加载检查（可选，`--preload-only`）

```sh
"$BIN" --preload-only --out /tmp/coreml-preload \
  --backend-config model=0.6b --backend-config voice=vivian
```

校验本地缓存 → TTSKit 加载 6 个模型 + tokenizer →（若 `prewarm=true` 先编译）→ 预建 prompt cache；
打印 metadata/启动 JSON 并写 `<out>/startup.json`，不生成语音。冷启动的进程外计时由 lead 负责；`run` 每次也会写
`<out>/startup.json`，其中 `backend_ready_uptime_ns - cli_entered_uptime_ns` 即 CLI 入口到 backend ready 的单调时钟差，
`process_age_at_backend_ready_seconds` 来自 `kinfo_proc.p_starttime`（进程启动→ready 的近似值）。

### 3.3 六句预筛（`run`，内部调用 `Benchmark.execute(CoreMLBackendFactory.make, config:)`）

```sh
"$BIN" run \
  --run-id coreml-0.6b-vivian-all-prescreen \
  --out results/screen/coreml/coreml-0.6b-vivian-all-prescreen \
  --config-id coreml-0.6b-vivian-all \
  --corpus Resources/corpus.v1.json \
  --ids Z1,E1,Z4,E4,C1,A3 \
  --phase prescreen --round 0 --attempt 1 \
  --seed-group fixed --timeout 180 \
  --backend-config model=0.6b --backend-config voice=vivian --backend-config compute=all
```

- 默认 `--out` 为 `results/runs/<run-id>`（与 `voice-bench` 一致）；预筛显式传 `--out results/screen/coreml/<run-id>`。
- 默认 `--backend coreml`，也接受 `--backend coreml-ttskit`；传别的值显式报错。`--config <BenchmarkConfig.json>` 可用
  （与 `voice-bench` 相同：传的是 `BenchmarkConfig` 本身，不是 harness 写出的 `config-*.json` 快照；若要从快照复用，
  取其中的 `config` 字段另存。config 内 `backendName` 必须是 `coreml`/`coreml-ttskit`，否则报错；已用抽取的
  `config` 做过 `--preload-only --config` 实测）。
- 支持与 `voice-bench` 同名的 `--run-id --config-id --out --corpus --phase --round --attempt --seed-group --seed
  --stream --no-stream --timeout --backend --backend-config k=v --load-condition --ids`。
- 退出码：0 成功（即使个别句子 status 非 ok，与原 `voice-bench` 一致）；1 运行失败；2 参数错误。
- stdout 只输出 summary JSON；进度/加载日志到 stderr。每个输出目录含 `sentences.csv`、`audio/*.wav`、`chunks/*.jsonl`、
  `summary-*.json`、`config-*.json`（含冻结的 `backendMetadata`）与 `startup.json`。
- 结果目录里的 `README.md` 由 `tools/coreml/summarize_screen.py` + 人工观察生成；**音频待人工听辨**。

### 3.4 流式验证

```sh
"$BIN" run --run-id coreml-0.6b-vivian-all-prescreen-stream \
  --out results/screen/coreml/coreml-0.6b-vivian-all-prescreen-stream \
  --config-id coreml-0.6b-vivian-all --corpus Resources/corpus.v1.json \
  --ids Z1,E1,Z4,E4,C1,A3 --phase prescreen --timeout 180 --stream \
  --backend-config voice=vivian --backend-config compute=all
```

`request.stream=true` 时把 TTSKit 原生 `SpeechProgress.audio` 增量逐块 `emit`；`false` 时等整句完成，用
`SpeechResult.audio` 一次 `emit`。`chunks/*.jsonl` 记录块到达时间/样本数，`sentences.csv` 记录首块、首个含语音块、
语音起点、200 ms 有效缓冲就绪、欠载模拟等。

### 3.5 预热与多轮（同一已加载 backend 实例；正式测量用）

```sh
"$BIN" run \
  --run-id coreml-0.6b-vivian-all-formal \
  --out results/runs/coreml-0.6b-vivian-all-formal \
  --corpus Resources/corpus.v1.json \
  --phase formal --round 0 --rounds 5 --warmup-ids Z1,E1 \
  --inter-round-sleep-ms 1000 --timeout 180 \
  --backend-config voice=vivian --backend-config compute=all
```

- `--warmup-ids Z1,E1,...`：正式批次前在**同一进程、复用同一个已加载 backend 实例**跑一轮 `phase="warmup"`，
  写入**同一输出目录**（`sentences.csv` 追加 warmup 行；`summary-warmup-r<round>-a<attempt>.json`、
  `config-warmup-r<round>-a<attempt>.json`；`audio/`、`chunks/` 同目录）。沿用首轮 `round`/`attempt`/`seed-group`/
  `stream`/`timeout`，使 warmup 的派生 seed 与首轮一致；**不计入正式轮**，只留档。
- `--rounds N`：同一进程复用同一 backend 实例依次跑 `round = --round + 0..N-1`（`attempt` 仍取 `--attempt`）。
  每轮各自 `summary-<phase>-r<round>-a<attempt>.json`，`sentences.csv` 追加；正式轮分析请按 `phase`/`round` 过滤。
- `--inter-round-sleep-ms <ms>`：`warmup → round 0` 及各轮之间 sleep（默认 0）。
- 实现：CLI 的 `BackendHolder` 缓存首次 `CoreMLBackendFactory.make` 返回的 backend（TTSKit 实例与 6 个 Core ML 模型
  常驻，不重载）；每次 `Benchmark.execute` 都走 holder 工厂，只有第一次触发加载/预热/prompt cache 构建。
  加载耗时只在第一次、并记入各 pass 的 `config-*.json` metadata 与 `startup.json`；`startup.json` 另记
  `warmup_ids`、`rounds`、`inter_round_sleep_ms`、`benchmark_call_seconds`（所有 pass 合计）。
- stdout：单 pass（无 warmup 且 `--rounds` 未用或为 1）仍是单个 `RunSummary`（与 `voice-bench` 兼容）；带 warmup 或
  `--rounds > 1` 时输出 `{"runID":..., "warmup":[RunSummary...], "runs":[RunSummary...]}`。权威明细始终在文件里。
- 注意（harness 既有命名）：`audio/`、`chunks/` 文件名只含 `sampleID-round-attempt`；同一 pass 内重复列出同一个
  sampleID（如 `--warmup-ids Z1,Z1,Z1`）会复用/覆盖同一音频文件名（CSV 行仍逐条追加）。需要三条独立 warmup 音频时
  请在 `--warmup-ids` 用不同样句。

### 3.6 逐请求 seed 验证（`seedcheck`）

```sh
"$BIN" seedcheck --corpus Resources/corpus.v1.json --ids Z1 \
  --seeds 42,42,7 --out results/screen/coreml/seedcheck-0.6b-vivian \
  --backend-config voice=vivian --backend-config compute=all
```

同一进程内按 `(sample, seed)` 顺序生成（`stream=false`），输出每行 `audio_sha256`（Float32 小端位模式的 SHA-256）、
样本数、耗时、WAV；`checks` 给出同 seed 重复是否逐位一致、不同 seed 是否改变音频。`--lang-override ja-JP`
可用于验证不支持语言的显式报错路径（会记录在 `entries[].error`，`checks.error_entries>0`，命令仍退出 0 以便留证）。

### 3.7 摘要与独立复算

```sh
"$BIN" summarize --csv results/screen/coreml/<run-id>/sentences.csv
python3 tools/coreml/summarize_screen.py results/screen/coreml/<run-id> --out /tmp/summary.md
python3 tools/coreml/verify_manifest.py --manifest results/screen/coreml/model-manifest-0.6b.json --check-hf
```

## 4. `--backend-config` 键（写入 `BenchmarkConfig.backendConfig` 或 CLI 重复 `--backend-config k=v`）

未知键、空值、非法枚举/布尔/整数都会抛 `CoreMLBackendError[invalid_configuration]` 并列出允许值；**不会静默忽略配置**。

| 键 | 默认 | 允许值 | 说明 |
| --- | --- | --- | --- |
| `model` | `0.6b` | `0.6b` \| `1.7b` | 选 `TTSModelVariant`、`versionDir`（`12hz-0.6b-customvoice` / `12hz-1.7b-customvoice`）与组件变体；1.7B 本次未下载/未测 |
| `voice` | `vivian` | `ryan` `aiden` `ono-anna` `sohee` `eric` `dylan` `serena` `vivian` `uncle-fu` | 必须是 `Qwen3Speaker` 之一；未知声线在加载前显式报 `unsupported_voice`，不落入 TTSKit 的 `?? .ryan` fallback |
| `compute` | `all` | `all` \| `cpuOnly` \| `cpuAndGPU` \| `cpuAndNeuralEngine` | 统一应用到 6 个 Core ML 组件（见 §5.3） |
| `embedder_compute` | 同 `compute` | 同上 | 覆盖 `text_projector` + `code_embedder` + `multi_code_embedder` 三个 embedder 组件 |
| `code_decoder_compute` | 同 `compute` | 同上 | 覆盖 `code_decoder` |
| `multi_code_decoder_compute` | 同 `compute` | 同上 | 覆盖 `multi_code_decoder` |
| `speech_decoder_compute` | 同 `compute` | 同上 | 覆盖 `speech_decoder` |
| `speech_decoder_mode` | `latency` | `latency` \| `throughput` | `latency`→`Qwen3SpeechDecoderMode.latencyOptimized`（函数名 `latency`，每步 1 个 RVQ 帧 = 1920 样本）；`throughput`→`.throughputOptimized`（函数名 `throughput`，每步 4 帧） |
| `multi_code_decoder_mode` | `stepped` | `stepped` \| `fused` | `stepped`→`.stepped`（逐位置）；`fused`→`.fused`（整帧，图内 Gumbel 采样）；均需对应 multifunction 资产（已下载） |
| `prompt_cache` | `multi` | `multi` \| `single` \| `off` | 适配层扩展：见 §5.4；`single` 恢复 TTSKit 上游单槽行为，`off` 每请求清空强制全 prefill |
| `download_base` | `.local/coreml/models` | 路径 | 相对当前工作目录解析为绝对路径；HF 缓存根 + tokenizer 默认根 |
| `download_revision` | `065712357592bc0d194cf7cd91852c5cde3eb1b8` | HF revision | 默认固定 sha；只在 `--download-only` 生效；`run` 时与 marker 比对，不一致报错 |
| `tokenizer_folder` | `<download_base>/tokenizer/qwen3-0.6b` | 路径 | 扩展键；本地 tokenizer 目录（含 3 个文件） |
| `tokenizer_revision` | `c1899de289a04d12100db370d81485cdf75e47ca` | HF revision | 扩展键；`--download-only` 拉取/校验用；`run` 时与 tokenizer marker 比对 |
| `prewarm` | `false` | `true` \| `false` | `true` 时先 `prewarmModels()`（顺序编译、丢弃权重）再 `loadModels()`；耗时分别记入 metadata |
| `seed` | 未设置 | uint64 | 仅当 `Request.seed == 0` 时的默认值；正常 harness 派生 seed 非 0，`Request.seed` 始终生效（见 §5.2） |
| `verbose` | `false` | `true` \| `false` | `true` 时把 TTSKit 内部日志经回调写到 stderr（默认关闭，stdout 保持纯 JSON） |

> 预筛使用 `model=0.6b voice=vivian compute=all`（其余取默认：`latency` / `stepped` / `prompt_cache=multi` / 不 prewarm）。

## 5. 实现要点（核对自 TTSKit `65e902c` 源码）

### 5.1 音频格式与流式语义

- 采样率：`Qwen3TTSConstants.sampleRate = 24000`，`samplesPerFrame = 1920`。运行时读 `tts.sampleRate`
  （= `speechDecoder.sampleRate`），写入 `metadata["sample_rate"]`；本次实测为 **24000 Hz**。`emit` 的每个块都是
  `[Float]` 单声道原生 PCM；`stream=false` 的 `result.sampleRate` 与 `tts.sampleRate` 不一致会抛
  `protocol_violation`，harness 也会把句内采样率变化记为 `invalid_sample_rate`。
- **`SpeechProgress.audio` 是增量**：`Qwen3TTS/SpeechStreamWriter.swift` 的 `emitDecodedBuffer` 把当前 flush 的
  `samples` 追加进 `collectedAudio`，再把同一个 `samples` 放进 `SpeechProgress.audio` 回调；不是累计值。
  `TTSKit.generate` 在单块（`chunkingStrategy=.none`）快路径把 callback 直接传给 `primaryTask.run`，
  `latency` 模式每 1 个 RVQ 帧 flush 一次（约 1920 样本；最后不足一帧的 padded flush 会裁掉 pad 样本），
  `throughput` 模式每 4 帧 flush 一次。空块不 emit。
- `stream=true` 的适配层在每次回调里只 `emit(progress.audio, sampleRate)`；`stream=false` 不设 callback，
  完成后只 `emit(result.audio, result.sampleRate)` 一次。
- **防重复/漏发校验**：流式路径对每个 emit 块累计样本数并计算 Float32 小端位模式的 SHA-256；`generate` 返回后
  与 `SpeechResult.audio` 的样本数和摘要比较，不一致抛 `protocol_violation`（不会把重复/累计音频当成功）。
  另以 `chunk_count`、`samples`、`chunks/*.jsonl` 在 harness 侧留证。
- 实测块样本数、到达时间见 `results/screen/coreml/*stream*/chunks/*.jsonl`。

### 5.2 逐请求 seed（TTSKit 读取点与适配）

- TTSKit 读取点：`TTSKit.swift` 的 `public let seed`（init 时从 `TTSKitConfig.seed` 拷贝，之后不可变）；
  `createTask()` 里 `let derivedSeed = seed.map { $0 ^ taskCounter }; taskCounter += 1`，并以
  `GreedyTokenSampler(seed: derivedSeed)` 构造采样器。采样器用于 codec-0 `sampleCodec0`、多头 `sampleMultiHead`，
  以及 `fused` 模式图内 Gumbel 噪声 `gumbelNoise`（`Utilities/Sampling.swift`）。因此：
  1) 只在 init 设置 seed 无法逐请求改变；2) 即便只在 init 设置，每次 `generate` 还会 XOR 内部 taskCounter。
- 适配：`RequestSeededTTSKit: TTSKit` override `open func createTask(progress:)`，用当前请求 seed 直接构造
  `GreedyTokenSampler(seed: requestSeed)`（不 XOR）。`generate` 串行（`AsyncMutex`），`beginRequest` 设置 seed 并重置本句采样记录，
  结束用 `defer` 清空 seed。`TTSKit.generate` 内部的 primary task、prompt-cache 构建 task 与（若分块）各 chunk task
  都走该 override，所以同一请求内所有随机抽取用同一 `Request.seed`。
- 验证：`seedcheck` 同进程同句同 seed 两次 → `audio_sha256` 逐位相同；不同 seed → 不同。结果见 §7 与
  `results/screen/coreml/seedcheck-0.6b-vivian/`。`backendConfig.seed` 仅作为 `Request.seed==0` 的默认值，不覆盖
  正常 harness 派生的 `Request.seed`。
- 注意：不同后端的同号种子不代表等价采样；本适配只保证“TTSKit 采样器收到的是 `Request.seed` 原值”。

### 5.3 计算单元（同图四组）

- 文档要求同一 Core ML 图分别请求 `cpuOnly`、`cpuAndGPU`、`cpuAndNeuralEngine`、`all`。TTSKit 的 `ComputeOptions`
  默认是 `embedder=cpuOnly`、其余 `cpuAndNeuralEngine`（一个混合默认，不属于四组之一）。
- 本适配的 `compute` **统一应用到全部四个字段/六个组件**（`text_projector`、`code_embedder`、
  `multi_code_embedder`、`code_decoder`、`multi_code_decoder`、`speech_decoder`），这样
  `compute=all|cpuOnly|cpuAndGPU|cpuAndNeuralEngine` 就是同图四组；`metadata["compute_units_effective"]` 与
  `compute.*` 逐组件记录实际请求值。
- 要复现 TTSKit 上游默认混合：`compute=cpuAndNeuralEngine embedder_compute=cpuOnly`。
- **未确认部分**：本次只记录“请求的 MLComputeUnits”。没有采集 Xcode Core ML 性能报告 / Instruments Core ML 与
  Neural Engine 轨迹，也没有对四种 compute 组做延迟对照；因此不能声称 ANE 实际参与或带来端到端收益（文档要求
  “没有可归属轨迹时标记未确认”）。1.7B/长跑/换机也均未测。

### 5.4 Prompt cache（适配层显式选择）

- TTSKit `generate` 会自动维护**单个** `promptCache` 槽（按 voice/language/instruction 匹配）；语言切换即重建
  （缓存的是 CodeDecoder 的 invariant prefix KV/MLState，见 `Utilities/PromptCache.swift`、`buildPromptCache`）。
  对中英交替的六句序列，上游默认会反复重付 prefix prefill。
- 本适配默认 `prompt_cache=multi`：在 backend 加载阶段为 `zh-CN→chinese`、`en-US→english` 各构建一次 TTSKit
  `TTSPromptCache` 并保留；每个请求前按 `Request.lang` 恢复对应缓存，`TTSKit.generate` 命中 `matches(...)` 不再重建。
  构建耗时单独记入 `metadata["prompt_cache_build_seconds"]`，**不计入逐句 total_ms**（相当于把一次性的 prefix
  prefill 放在加载阶段；TTSKit 自身也是缓存该 prefix 后复用）。
- 这是相对 TTSKit 上游单槽行为的适配层选择，已写入 metadata（`prompt_cache_policy=multi`、
  `prompt_cache_prebuilt=true`、`prompt_cache_keys`），并提供 `prompt_cache=single`（上游行为）与 `off`（强制重建）
  以便对照；各值互不替代、不会被静默改写。
- 影响：若 lead 要按“上游开箱行为”对比，需显式 `prompt_cache=single`；默认 multi 的数字不代表去掉 prompt cache
  的完全冷 prefill。冷启动/首句含构建耗时的总账请看 `startup.json` 的 `cli_to_backend_ready_seconds`。

### 5.5 生成参数（固定，实际值取自 TTSKit `GenerationOptions` 默认）

| 参数 | 值 | 来源/说明 |
| --- | --- | --- |
| `temperature` | `0.9` | `GenerationOptions.defaultTemperature` |
| `topK` | `50` | `GenerationOptions.defaultTopK` |
| `repetitionPenalty` | `1.05` | `GenerationOptions.defaultRepetitionPenalty` |
| `maxNewTokens` | `245` | `GenerationOptions.defaultMaxNewTokens` |
| `concurrentWorkerCount` | `0` | 默认；`chunkingStrategy=.none` 时只有 1 个 chunk，不产生并发 |
| `chunkingStrategy` | `.none` | **唯一覆盖项**：一条整句 = 一个生成请求，不做 sentence 切分/跨块 crossfade（符合预筛“同一声线整句”） |
| `targetChunkSize` / `minChunkSize` | `nil` | 不参与（chunking=.none） |
| `instruction` | `nil` | 0.6B 不支持 voice direction；不注入 |
| `forceLegacyEmbedPath` | `false` | 默认走 macOS 15+ MLTensor 路径 |

全部实际值在 `metadata["generation.*"]` 与 `config-*.json` 的 `backendMetadata` 中冻结；不提供逐参数 CLI 覆盖
（避免“配置悄悄变了”）；如需改参数属于代码/新配置变更，应另起 run-id。

### 5.6 语言、声线与失败行为

- 语言映射仅 `zh-CN → "chinese"`、`en-US → "english"`；`Request.lang` 其他值在调用 TTSKit 前抛
  `unsupported_language`（TTSKit 内部对未知 language 会 `?? .english`、未知 voice 会 `?? .ryan`，本适配不允许静默
  fallback）。`--lang-override ja-JP` 的 `seedcheck` 记录见 §7。
- 声线校验见 §4；`voice` 由 backend 配置固定，`Request` 不含声线字段。
- 失败：模型/组件/tokenizer 缺失或 marker 不匹配 → `model_not_prepared`/`tokenizer_not_prepared`；
  TTSKit init/load/prewarm/prompt cache 失败 → `generation_failed`；generate 异常 → `generation_failed`（带请求 id 与原始
  TTSKit 错误）；流式与 `SpeechResult` 不一致 → `protocol_violation`；空文本 → `invalid_configuration`。
  harness 侧超时记为 `timeout` 并停止后续句子；空输出记为 `empty`；均不会写成 `ok`。
- 不支持的参数/配置以 `CoreMLBackendError[...]` 前缀进入逐句 CSV `error` 列，便于复查。

### 5.7 截断与 EOS 校验

从 `adapter_version=2` 起，流式与整句共用结束校验。TTSKit `65e902c` 的
`Qwen3GenerateTask.runGenerationLoop` 在循环前采样一次 codec-0，此后每帧再采样一次。
最后一次采样就是循环检查的结束标记。适配器把全部采样和 Gumbel 噪声调用转发给原有的同一个
`GreedyTokenSampler`，只记录 codec-0。适配器不依赖日志，也不根据 WAV 时长推测停止原因。

- 单句的 `chunks/*.metrics.json` 包含 `sampleID`、`codec0Draws`、`lastCodec0`、`codecFrames` 和 `eos`。尚未取得的数值省略。
- 末次标记为 `Qwen3TTSConstants.codecEOS` 时记 `observed`，包括恰好在上限采到 EOS 的情形。首个标记为 EOS 且没有音频时仍记 `status=empty`。
- 末次标记非 EOS 时记 `missing`，报 `generation_failed`。KV 已满、达到 `maxNewTokens` 或触及音频与文本 token 比例上限均可能导致这种情况。`SpeechResult` 不提供具体原因。
- 请求中途失败或采样次数与 `codecFrames + 1` 不符时记 `unconfirmed`。对已返回结果的计数不符报 `protocol_violation`。已经流出的 PCM 可能保留为诊断 WAV，失败句不参与选优。

历史版本的成功记录无法证明采到了 EOS。升级 TTSKit 或改变分块策略时，需要重新核对采样次数与结束条件。
从仓库根目录可运行无需模型的边界测试。

```sh
cat Backends/CoreML/CoreMLCodecTrace.swift tools/coreml/test_codec_trace.swift | swift -
```

## 6. 模型缓存与占用

- 模型缓存位于仓库根目录下的 `.local/coreml/models/`，由 Git 忽略。本机占用约 **1.1 GB**，包括 `.cache/huggingface/download` 元数据和版本标记。
- 回执：`results/screen/coreml/model-manifest-0.6b.json`（`--download-only --manifest …` 生成，stdout 同内容）。
  下载时间 2026-12-25 00:29:01 → 00:41:15（**720.35 s**，首次下载 `model_was_cached_before=false`）；
  下载/校验与正式计时完全分开。下载过程中 huggingface.co 出现间歇 TLS 失败，适配层重试后成功。
- 内容（`--check-hf` 已对照 HF 该 revision 的 LFS SHA-256 / git blob SHA-1 全部一致，并确认 manifest 恰好覆盖
  所选组件 glob 的 30 个文件）：

| 项 | 文件数 | 字节 | 说明 |
| --- | ---: | ---: | --- |
| 权重（6 个组件） | 30 | 1,091,017,762（1.016 GiB） | TTSKit 只下载所选变体：`text_projector` W8A16、`code_embedder`/`multi_code_embedder` W16A16、`code_decoder` W8A16-stateful、`multi_code_decoder` W8A16-multifunction、`speech_decoder` W8A16-multifunction。仓库 0.6b 目录下另有未选中的 `multi_code_decoder`/`speech_decoder` W8A16 两套（合计约 225 MB）不下载；全变体 40 文件约 1.226 GiB |
| tokenizer | 3 | 11,433,112（10.9 MiB） | `Qwen/Qwen3-0.6B@c1899de…` 的 `config.json`、`tokenizer_config.json`、`tokenizer.json` |
| **合计** | 33 | **1,102,450,874（1.027 GiB）** | 逐文件大小与 SHA-256 见 manifest |

- 组件字节：`code_decoder` 424.4 MiB（最大单文件 `weight.bin` 443,885,568 B）、`text_projector` 302.8 MiB
  （`weight.bin` 317,464,640 B）、`multi_code_decoder` 137.6 MiB、`speech_decoder` 109.7 MiB、
  `multi_code_embedder` 60.0 MiB、`code_embedder` 6.0 MiB。
- revision 与摘要：权重 `065712357592bc0d194cf7cd91852c5cde3eb1b8`；tokenizer
  `c1899de289a04d12100db370d81485cdf75e47ca`；`model_manifest_sha256 = 2025aa9bd10acbd52bb7ac4612e4421642485b378217c66b35575e79549fd886`。
  校验输出：`local manifest check: model=30/30 tokenizer=3/3 bytes=1102450874 (1.027 GiB)`；
  `HF cross-check: files verified=33`；`OK: manifest, local files and HF revision content all match`。
- 标记文件：权重目录 `.ttskit-download.json`（repo/revision/variants_installed/component_variants/manifest digest），
  tokenizer 目录 `.ttskit-tokenizer.json`（repo/revision/3 个文件的 sha256）。`make` 时若缺 marker、revision 不符、
  variant 未安装、组件/tokenizer 缺失 → 显式报错，不联网、不替换。
- **Core ML 编译缓存注意事项**（冷启动口径）：同一构建、同一机器上——
  - 首次 `--preload-only`（`results/screen/coreml/preload-0.6b-vivian-all/startup.json`）：`loadModels` **26.53 s**
    （TTSKit modelLoad 25.47 s + tokenizer 1.06 s），prompt caches 1.34 s，CLI 入口→ready **27.87 s**（进程启动→ready 28.18 s）。
  - 之后的新进程（命中 Core ML 编译缓存，但仍为新进程）：`loadModels` 0.89–1.12 s（modelLoad 0.21–0.27 s +
    tokenizer 0.67–0.85 s），prompt caches 0.59–0.94 s，CLI 入口→ready **1.47–1.93 s**。
  - 因此“新进程”不等于“首次安装/首次编译”；lead 做冷启动 3 次时需标注编译缓存是否已存在（本次首次 27.87 s 是编译缓存
    冷的一次，复测是编译缓存热）。Core ML 编译缓存的存放位置/是否可清理未审计。

## 7. 六句预筛结果（`results/screen/coreml/`）

> **状态：6/6 句生成与记录成功（推理链路、采样率、流式分块可用）；人工听辨：待人工听辨（未通过、未淘汰）。**
> 以下为 2026-12-25 在 Apple M5 / macOS 27.3 / **release** 构建上的**预筛观察**（n=6、单轮、非正式 P95），
> 不替代 lead 的筛选判定，也不构成“预筛通过”。权威明细在各 run 目录的 `sentences.csv`、`chunks/`、`summary.md`、
> `config-*.json`、`startup.json`。

### 7.1 预筛配置与命令

- 配置 `coreml-0.6b-vivian-all`：`model=0.6b voice=vivian compute=all`（6 组件均 all）、`speech_decoder_mode=latency`、
  `multi_code_decoder_mode=stepped`、`prompt_cache=multi`（加载阶段预建 zh/en 两个 prefix cache，0.59–0.94 s，不计入
  逐句 total）、`prewarm=false`。生成参数见 §5.5（temperature 0.9 / topK 50 / repetitionPenalty 1.05 /
  maxNewTokens 245 / chunkingStrategy=.none）。`seed-group=fixed`（每句 seed 见 CSV `seed` 列）。
- 运行目录（均 `phase=prescreen`, round 0, attempt 1, timeout 180 s）：
  - `coreml-0.6b-vivian-all-prescreen/`：六句 `Z1,E1,Z4,E4,C1,A3`，`stream=false`（整句）
  - `coreml-0.6b-vivian-all-prescreen-stream/`：同六句、同 fixed seeds，`stream=true`（原生流式）
  - `coreml-0.6b-ryan-all-prescreen-en/`：`E1,E4`，`voice=ryan`（英文原生声线，整句；仅作对照样本）
  - `preload-0.6b-vivian-all/`：首次 `--preload-only` 启动记录（27.87 s，见 §6）
  - `seedcheck-0.6b-vivian/`：逐请求 seed 验证；`error-probes/`：错误路径证据；`smoke-warmup-rounds-0.6b-vivian/`：多轮/预热 CLI 冒烟
- 每个 run 的 `summary.md` 由 `tools/coreml/summarize_screen.py` 生成，开头即标注“无人听辨/待人工听辨”。

### 7.2 六句整句（`stream=false`，vivian）

| id | 语言 | 状态 | 音频时长 s | total_ms | RTF | samples | 采样率 | chunks | RSS / peak MB | 音频 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Z1 | zh-CN | ok | 4.48 | 3399.0 | 0.759 | 107520 | 24000 | 1 | 619 / 619 | `audio/Z1-r0-a1.wav` |
| E1 | en-US | ok | 6.00 | 4518.8 | 0.753 | 144000 | 24000 | 1 | 660 / 660 | `audio/E1-r0-a1.wav` |
| Z4 | zh-CN | ok | 4.80 | 3627.7 | 0.756 | 115200 | 24000 | 1 | 667 / 667 | `audio/Z4-r0-a1.wav` |
| E4 | en-US | ok | 6.16 | 4591.6 | 0.745 | 147840 | 24000 | 1 | 675 / 675 | `audio/E4-r0-a1.wav` |
| C1 | zh-CN | ok | 8.32 | 6269.6 | 0.754 | 199680 | 24000 | 1 | 682 / 682 | `audio/C1-r0-a1.wav` |
| A3 | zh-CN | ok | 6.16 | 4652.0 | 0.755 | 147840 | 24000 | 1 | 685 / 685 | `audio/A3-r0-a1.wav` |

- 逐句 total 3.40–6.27 s，RTF 0.745–0.759；`stream=false` 只有一个块，故 `first_chunk_ms = first_speech_block_ms =
  buffer_ready_ms = total_ms`（整句完成才可读，**不是**流式首块指标）；`underruns` 不适用（空）。
- 进程 RSS 从 619 MB 到 685 MB（逐句完成时采样，含模型常驻；非长跑结论）。
- 音频均为 24 kHz 单声道 16-bit PCM WAV（harness `WAVWriter`；原生 Float 样本数见 `samples`）。

### 7.3 六句原生流式（`stream=true`，vivian，同 fixed seeds）

| id | 状态 | total_ms | RTF | chunks | first_chunk_ms | first_speech_block_ms | onset_ms | 200ms 缓冲就绪 ms | underruns | samples |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Z1 | ok | 3457.0 | 0.772 | 56 | 125.2 | 594.9 | 480 | 730.4 | 0 | 107520 |
| E1 | ok | 4519.0 | 0.753 | 75 | 128.7 | 324.9 | 200 | 458.5 | 0 | 144000 |
| Z4 | ok | 3809.6 | 0.794 | 60 | 129.0 | 529.7 | 460 | 735.7 | 0 | 115200 |
| E4 | ok | 4664.0 | 0.757 | 77 | 125.6 | 318.7 | 190 | 452.0 | 0 | 147840 |
| C1 | ok | 6295.4 | 0.757 | 104 | 130.8 | 526.0 | 430 | 661.4 | 0 | 199680 |
| A3 | ok | 4712.7 | 0.765 | 77 | 134.0 | 649.0 | 480 | 799.3 | 0 | 147840 |

- 每块均为 **1920 样本**（80 ms，latency 模式 1 RVQ 帧/回调）；块数 56/75/60/77/104/77；首块 125–134 ms；
  首含语音块 318.7–649.0 ms；200 ms 有效缓冲就绪 452.0–799.3 ms；harness 播放模拟 **underruns=0**（6/6）。
- 与 `stream=false` 同句对比：`samples` 相同，且 6 个 WAV 逐字节 SHA-256 相同
  （Z1 `b55e3123…`、E1 `8e9d0476…`、Z4 `58be0d1e…`、E4 `325c1e83…`、C1 `cd6c9ca6…`、A3 `b3782c51…`）——
  说明增量 emit 既没有重复也没有遗漏，且同 seed 下流式/整句生成结果一致（适配层另有 samples+SHA-256 的
  `protocol_violation` 校验）。
- 流式首块/首语音块/缓冲就绪已明显低于整句完成时间；但均高于文档初筛目标（首含语音块 P95 <300 ms、整句 <600 ms、
  RTF<0.30 等）；n=6 单轮观察，不作达标判断。
- 原始块到达时间与累计样本：`chunks/<id>-r0-a1.jsonl`。

### 7.4 英文原生声线 ryan（整句，仅 E1/E4）

| id | 状态 | 音频时长 s | total_ms | RTF | samples | RSS MB | WAV |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| E1 | ok | 7.60 | 5591.4 | 0.736 | 182400 | 628 | `audio/E1-r0-a1.wav` |
| E4 | ok | 10.24 | 7393.2 | 0.722 | 245760 | 645 | `audio/E4-r0-a1.wav` |

- 同文本下 ryan 音频比 vivian 更长（E1 7.60 vs 6.00 s；E4 10.24 vs 6.16 s），RTF 相近（0.72–0.74）；未听辨。
- 未跑 ryan 的六句全集，也不与 vivian 做听感结论；只提供英文原生声线对照样本。

### 7.5 逐请求 seed 验证（`seedcheck-0.6b-vivian/seedcheck.json`）

同进程顺序生成（`stream=false`，voice=vivian，prompt cache=multi）：

| 样本 | seed | 次数 | 状态 | samples | 每次 audio_sha256（Float32 位模式） |
| --- | ---: | ---: | --- | ---: | --- |
| Z1 | 42 | 2 | ok | 145920 | `f13fbd8d25b9f5c7a3b3…`（两次相同） |
| Z1 | 7 | 1 | ok | 126720 | `94338f9beb72d62a2229…`（与 42 不同） |
| E1 | 42 | 2 | ok | 167040 | `47182d489d53f2c6e54d…`（两次相同） |
| E1 | 7 | 1 | ok | 176640 | `a467b766d172f83753c6…`（与 42 不同） |

`checks`: `same_seed_identical=true`（Z1/E1 seed 42 两次逐位一致）、`different_seed_changes_audio=true`、
`all_ok=true`、`error_entries=0`。同 seed 两次生成之间没有 taskCounter XOR 干扰；不同 seed 确实改变音频。
每行 WAV 在 `seedcheck-0.6b-vivian/audio/`。注：seed=42 的音频与预筛 fixed-seed 音频不同是预期（预筛 seed 由
`StableSeed.derive` 得到，不是 42）；`seedcheck` 的 total_ms 是另一组 seed 下的观察值。

### 7.6 错误路径与多轮冒烟

- `error-probes/`（每个 `.stderr.log` 为实际输出，退出码 1）：
  - `voice=ryan2` → `CoreMLBackendError[unsupported_voice]`（在加载前拒绝，列出 9 个合法声线）
  - `compute=quantum` → `[invalid_configuration]`（列出 `all|cpuOnly|cpuAndGPU|cpuAndNeuralEngine`）
  - `bogus=1` → `[invalid_configuration]` unknown key（列出全部支持键）
  - `model=3b`、`speech_decoder_mode=fast`、`multi_code_decoder_mode=weird`、`prewarm=maybe`、`seed=abc` → 各自显式报错
  - `lang-ja-JP`（`seedcheck --lang-override ja-JP`）→ `CoreMLBackendError[unsupported_language]: Request.lang='ja-JP' … supported: zh-CN, en-US`，
    记录在 `lang-ja-JP/seedcheck.json` 的 `entries[].error`（`error_entries=1`，`all_ok=false`）；未落入 TTSKit 的英语 fallback。
- `smoke-warmup-rounds-0.6b-vivian/`（**仅验证 CLI 调度，不是正式测量**）：`--warmup-ids Z1 --rounds 2 --ids E4
  --inter-round-sleep-ms 100 --phase smoke`；同一进程只加载一次（load 0.885 s），warmup Z1 3335.8 ms，smoke r0 E4
  4616.6 ms，r1 E4 4634.5 ms；CSV 三行 phase=warmup/smoke/smoke；`config-warmup-r0-a1.json`、`config-smoke-r0-a1.json`、
  `config-smoke-r1-a1.json` 齐全；`startup.json` 中 `warmup_ids=["Z1"]`、`rounds=2`、`inter_round_sleep_ms=100`、
  `benchmark_call_seconds=14.275`；stdout 为 `{"warmup":[…],"runs":[…],"runID":…}`。

### 7.7 待人工听辨（未完成）

- **尚未有人听过上述任何音频**；不得写“预筛通过”。需要听者先听写、后对 `docs/corpus.md#六句听辨答案` 核对：
  Z1/E1（国航 1234、09L、起飞许可；同席位中英切换）、Z4/E4（国航 017、09R 外等待、首位 0）、
  C1（滑行至 27R 外等待、联系塔台 118.1）、A3（川航 8633、复飞、爬升保持 1200 米）。
- 听辨项：关键字段是否完整/正确（呼号、前导零、左右、等待动作、频率、复飞、高度与单位）、有无吞词/错读/异常尾音、
  中英是否像同一位管制员、语速与停顿；听辨结论与去留依据由 lead/听辨组填写。
- 在人工听辨完成前：状态只写“**已生成，待人工听辨**”；不能由 RTF/延迟数字推断音质或正确性。

## 8. 未完成项与限制

- **人工听辨未做**：所有预筛音频只完成生成与记录，均标注“待人工听辨”；未核对关键字段，不得写“通过”。
- **1.7B**：未下载（约 2.2 GB 以上）、未构建/未测；`model=1.7b` 配置已解析但本次不提供结果。
- **ANE 归因**：未采 Xcode/Instruments 轨迹，四组计算单元的性能对照未做；只记录请求值。
- **正式测量**：未做冷启动重复采样、预热 3 次、20 句固定轮、交替轮、100/500 句长跑、带载测试；这些由 lead 排程。
- **release 构建**：预筛使用 release 二进制；debug 仅用于编译验证。首次编译缓存（CoreML 编译缓存）状态未单独审计，
  `load_seconds` 是当时实测（可能受已有编译缓存影响）。
- **下载网络**：本机到 `huggingface.co` 当时出现间歇 TLS 失败；已在下载路径加显式重试。下载耗时与正式计时分开。
- **TTSKit 缓存无 revision 目录**：依赖 marker + manifest + `verify_manifest.py --check-hf` 证明 revision 内容；
  切换 revision 需换 `download_base` 或清理缓存，适配层会显式拒绝混用。
- **`--config` 的 `backendName`**：必须为 `coreml`/`coreml-ttskit`；`BenchmarkConfig` 默认值 `simulator` 会被拒绝
  （除 `--download-only`/`--preload-only` 外），不静默改后端。
- **未改规格**：未改根 `Package.swift`、`Sources/VoiceBench`、`Sources/VoiceCLI`、`Tests`。唯一平台提示见 §2
  （TTSKit multifunction 资产实际需 macOS 15+，本次未改平台声明）。
