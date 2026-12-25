# BackendMLX — Swift 原生 MLX 语音后端

`MLXBackendFactory.make(_ config: [String: String]) async throws -> any SpeechBackend` 的 Swift/MLX 实现，供 `voice-bench-mlx`（`Backends/MLXCLI/`）在 Swift 正式计时中使用；不调用 Python。

- 模型：`mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` @ `049ef77fe8816b536193c0c25f9a214d17921282`（本地 HF snapshot，固定 revision，不下载、不换模型）。
- 依赖：`mlx-audio-swift` @ `ea001a1087a813abd1d73d7267fb9f807bddb319`（根 `Package.swift` 已 pin）；`mlx-swift` 0.33.1；Swift 6.4.4 / arm64。
- 使用、构建、正式流水线（`--warmup-ids` / `--rounds` / `--preload-only`）与复跑命令：见 [`tools/mlx-swift/README.md`](../../tools/mlx-swift/README.md)。
- 屏幕结果、听辨状态（待人工听辨，未通过）与校验证据：见 [`results/screen/mlx-swift/README.md`](../../results/screen/mlx-swift/README.md)。

## 契约要点

- `make` 只做校验 + 加载（不做 warmup 生成）；`generate` 不加载模型。加载耗时写入 metadata `load_seconds` 并输出 stderr。
- `generate(request, emit)`：
  - `request.stream == false`：模型返回完整波形后**一次 `emit([Float], sampleRate)`**。
  - `request.stream == true`：用 `generateStream(..., streamingInterval:)`，每个到达的非空 `.audio` **增量**块立即 `emit`；`.token` / `.info` / `.progress` 不产生音频；空块丢弃。
  - 单声道 native rate（实测 24000，metadata `sample_rate`/`sample_rate_verified`）；空输出、非有限值、异常 shape、生成异常均抛错。
  - 只应串行调用一个 backend 实例（上游模型非并发安全）。
- 参数（默认值即与 Python 预筛对齐的固定值）：`temperature=0.9`、`top_p=1.0`、`top_k=50`、`repetition_penalty=1.05`、`min_p=0.0`、`max_tokens=8192`、`streaming_interval=0.32`（4 tokens/块）。上游对 `max_tokens` 还有内部截断（`min(maxTokens, max(75, 6×prompt_tokens))`），metadata 注明。
- 种子：请求前 `MLXRandom.seed(request.seed)`；`GenerateParameters.seed` 也设置，但 pinned `Qwen3TTS.sampleToken` 只消费 MLX 隐式全局 PRNG（已审阅源码确认），所以必须显式 seed 全局状态。串行请求下逐请求生效；整句/流式同句跨进程字节级复现已验证。
- 声线：默认 `Vivian`；按 checkpoint `talker_config.spk_id` 白名单校验，不支持即 `unsupportedVoice` 报错（不 fallback）。支持 `"Speaker, instruction"` CustomVoice 写法。
- 语言：`Request.lang` 严格映射 `zh-CN→Chinese`、`en-US→English`；未映射值或 checkpoint 缺少该 language 即 `unsupportedLanguage` 报错（不 fallback，无 auto 检测）。实际传入即这些字符串。
- 模型目录：默认本地 snapshot；因上游 `fromModelDirectory` 会写 `tokenizer.json`，后端自动在 `.local/mlxswift/models/<repo>/` 建 symlink overlay 加载，**不写 HF 缓存**。`--model-path`/`--working-dir` 可覆盖。
- 失败：factory 校验/加载失败直接抛错（CLI exit 1，不写成功记录）；逐句失败由 `Benchmark.execute` 记为 `status=error` 并在 CSV 的 `error` 列保留明确原因。
- metadata：见 `BackendMLX.swift` 中 `meta["..."]`（backend、model_id/revision/path/overlay、quantization、voice、sample_rate、streaming、language、逐项 generation 参数、seed 机制、包/MLX 版本、load_seconds、config SHA256、device 等）；每次 run 冻结在 `config-*.json` 的 `backendMetadata`。

## 文件

- `BackendMLX.swift`：`MLXBackendInfo`、`MLXBackendError`、`MLXSpeechBackend`、`MLXBackendFactory`、checkpoint 探测/overlay/路径辅助。
- 同级 `../MLXCLI/main.swift`：`voice-bench-mlx` 可执行入口（参数、holder、warmup/rounds/preload、manifest）。

不要修改 `.build/checkouts/` 或根 `Package.swift` 来修上游行为；如需升级或改上游，先重跑六句与 seed/流式校验并更新证据。
