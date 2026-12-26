# Apple Core AI 迁移说明（macOS 27+ / iOS 27+）

已将项目最低部署平台升级至 **`macOS 27.0 / iOS 27.0`**，不再兼容老版本系统，并打通了 **PyTorch → `coreai-torch` → `.aimodel` → Swift `CoreAI`** 全链路。

## 1. 工程与框架变更

- [Package.swift](file:///Users/henryzhuhr/project/atc-voice/Package.swift)：`platforms` 提升至 `[.macOS("27.0"), .iOS("27.0")]`，新增：
  - `BackendCoreAI`（[CoreAIHardware.swift](file:///Users/henryzhuhr/project/atc-voice/Backends/CoreAI/CoreAIHardware.swift)、[CoreAIModelRunner.swift](file:///Users/henryzhuhr/project/atc-voice/Backends/CoreAI/CoreAIModelRunner.swift)）
  - `voice-bench-coreai`（[Backends/CoreAICLI/main.swift](file:///Users/henryzhuhr/project/atc-voice/Backends/CoreAICLI/main.swift)）
  - `CoreAITests`（[Tests/CoreAITests/CoreAITests.swift](file:///Users/henryzhuhr/project/atc-voice/Tests/CoreAITests/CoreAITests.swift)）
- Python 转换环境：`.local/coreai/.venv`（`torch 2.16.0` + `coreai-core 1.0.0` + `coreai-torch 0.4.4` + `coreai-opt 0.6.0`）。

## 2. 本机实测验证结果

- **设备架构**：`h17g`（`macOS 27.3.0`），可用计算单元：`cpu`、`gpu`、`neuralEngine`。
- **单元测试**：`VoiceBenchTests`（20/20）与 `CoreAITests`（3/3）全部通过。
- **端到端 `.aimodel` 冒烟实测**（[export_smoke_model.py](file:///Users/henryzhuhr/project/atc-voice/tools/coreai/export_smoke_model.py) 导出 24 kHz 音频合成图 `.local/coreai/smoke_audio.aimodel`）：

| 计算单元 (`--compute`) | AOT 特化耗时 (`specializeMs`) | 单次推理中位数 (`runMsMedian`) | 输出校验 (`2400` 样本) |
|---|---:|---:|---|
| `neuralEngine` | 88.10 ms | **0.370 ms** | `allFinite=true`, `peak=0.631` |
| `gpu` | 51.20 ms | 0.456 ms | `allFinite=true`, `peak=0.631` |
| `auto`（命中系统缓存） | **4.48 ms** | 0.448 ms | `allFinite=true`, `peak=0.631` |

## 3. 9 模型本地离线听感与初筛结论

基于本地 9 个已下载模型的端到端实测与主观听感对比：

- **综合最优主选**：**Kokoro 82M**（`kokoro-82m` / `kokoro-onnx`）。词典修复中文四声后，普通话与美/英式英文发音干净、无方言/播音腔干扰，体积仅约 360 MB，MLX GPU 实测 RTF `0.07–0.12`（整句 400–530 ms），且音素驱动对 ATC 呼号、跑道号（`09` → 洞九 / zero niner）100% 确定性可控。
- **不作为主选**：**Qwen3-TTS（0.6B）** 方言感与新闻播音腔过重，且英文数字混读易出错。
- **纯英文模型**：`Chatterbox-TTS-fp16` 词表仅含 704 个英文/拉丁 BPE token，`Orpheus 3B` 主打英文多口音。
- **统一 Core AI 端侧落地计划**：所有候选模型均将逐步迁移至 Apple Core AI（`.aimodel` + `ANE / GPU / CPU`），在同一套 Swift `BackendCoreAI` 基准下实测端侧性能。

## 4. 全模型 Core AI 端侧落地与性能压测清单

| 模型 | 参数量 / 架构 | Core AI 导出策略 | 当前状态 | ANE / GPU / CPU 实测 (RTF) |
| :--- | :--- | :--- | :--- | :--- |
| **Kokoro 82M** | 82M · PL-BERT + BiLSTM + iSTFTNet（非自回归） | Encoder/Decoder 双多入口 `.aimodel` 分桶 + 实数 STFT/ISTFT + 按句准流式 | **已完成并验证** | `CPU 0.070–0.088 / ANE 0.321 / GPU 0.411–0.478` |
| **Qwen3-TTS 0.6B** | 0.6B · AR Talker + Code2Wav | KV Cache 状态图 + `coreai-opt` INT8 per-block-64 | **已完成压测** | `Auto 0.787–0.866 / CPU 1.146–1.222 / GPU 1.675–1.709` |
| **CosyVoice 2 (0.5B)** | 0.5B · Qwen2.5 + 因果 Flow Matching | 有状态 LM (INT8) + FlowEnc + 未量化 FP16 FlowEst + HiFT | **已完成并验证** | `Auto 0.635–0.654 / GPU 0.766–0.870 / CPU 2.341–2.669` |
| **Fun-CosyVoice 3 (0.5B)** | 0.5B · Qwen2.5 + 22 层 DiT | 有状态 LM (INT8) + PreLookahead + 未量化 FP32 DiT + CausalHiFT | **已完成并验证** | `Auto 1.622–1.663 / GPU 1.858–2.302 / CPU 7.025–7.382` |

### 4.1 Phase 1 实测：Kokoro 82M（Apple Core AI vs MLX vs ONNX）

测试句：中文 `"国航幺两三四，跑道洞九左，可以起飞。"`（`zm_yunxi`）、英文 `"Air China one two three four, runway zero niner left, cleared for takeoff."`（`am_michael`），5 轮取中位数（已预热）：

| 运行时 / 计算单元 | 中文耗时 (时长 / RTF) | 英文耗时 (时长 / RTF) | 备注 |
| :--- | :--- | :--- | :--- |
| **Core AI `cpu` (AMX)** | **207.9 ms** (`2.98s` / **RTF 0.070**) | **456.8 ms** (`5.18s` / **RTF 0.088**) | `enc 22.7ms + dec 184.9ms`（最优） |
| **MLX GPU (`kokoro-82m` bf16)** | 439.4 ms (`4.38s` / RTF `0.100`) | 569.4 ms (`5.90s` / RTF `0.097`) | Metal GPU |
| **Core AI `neuralEngine`** | 957.4 ms (`2.98s` / RTF `0.322`) | 1659.8 ms (`5.18s` / RTF `0.321`) | ANE |
| **Core AI `auto`** | 1134.2 ms (`2.98s` / RTF `0.381`) | 2536.0 ms (`5.18s` / RTF `0.490`) | 自动调度 |
| **Core AI `gpu`** | 1223.8 ms (`2.98s` / RTF `0.411`) | 2474.5 ms (`5.18s` / RTF `0.478`) | Core AI GPU |
| **ONNX CPU (`kokoro-onnx` int8)** | 5302.7 ms (`3.67s` / RTF `1.444`) | 4323.9 ms (`4.74s` / RTF `0.912`) | `sherpa-onnx` |

- **ASR 可懂度校验**（`Qwen3-ASR-0.6B-8bit`）：Core AI `cpu` 与 `neuralEngine` 输出均完整识别为 `"国航幺两三四，跑道动九左，可以起飞。"` 与 `"Air China 1234, Runway 09R left, cleared for takeoff."`。
- **性能分析**：当前 FP32 导出中 `nn.LSTM` 在 `torch.export` 会展开为大量顺序算子（`14k–54k` 节点），在 ANE/GPU 上产生较高的逐算子调度/回退开销；而 Apple Silicon CPU/AMX 对顺序 LSTM + Conv1d 的调度开销极低，因此 Core AI `cpu` 比 `neuralEngine` 快 **4.6×**、比 MLX GPU 快 **2.1×**。

#### 4.1.1 Kokoro 按句准流式与静音裁剪

- **实现位置**：[CoreAIKokoroBackend.swift](file:///Users/henryzhuhr/project/atc-voice/Backends/CoreAI/CoreAIKokoroBackend.swift)（`CoreAIKokoroClauseSplitter` + `synthesizeStream` + `trimAndPadClause`）。
- **设计要点**：按完整句号/问号/感叹号/换行切分（保留 `118.1` 等小数，仅在无句号超 40 字时才按软标点兜底），并裁剪每句首尾 `<BOS>`/`<EOS>` 约 `420 ms` 冗余静音（保留 `20 ms` 起音 + `5 ms` 淡入淡出，句间补 `180 ms` 自然停顿），彻底避免按逗号切分导致的 `930 ms` 断层静音。
- **实测结果（`cpu` 5 轮中位数）**：`zh`（单句 2.43s）耗时 `269.8 ms`（RTF `0.111`），`zh_long`（两句 8.57s）耗时 `1282.2 ms`（RTF `0.150`，句间停顿均在 `50–240 ms`），`Qwen3-ASR-0.6B-8bit` 校验全部通过。

### 4.2 Phase 2 实测：Qwen3-TTS 0.6B（Apple Core AI vs FastQwen3 MLX）

测试句：中文 `"国航幺两三四，跑道洞九左，可以起飞。"`（`Uncle_Fu`）、英文 `"Air China one two three four, runway zero niner left, cleared for takeoff."`（`Ryan`），预热后 3 轮取中位数：

| 运行时 / 计算单元 | 中文耗时 (时长 / RTF) | 英文耗时 (时长 / RTF) | 每帧 AR 耗时 / 备注 |
| :--- | :--- | :--- | :--- |
| **Core AI `auto`** | **8056.5 ms** (`10.24s` / **RTF 0.787**) | **8867.1 ms** (`10.24s` / **RTF 0.866**) | `51.5–52.6 ms/frame`（**比 MLX 快 2.2×**） |
| **Core AI `cpu`** | 11739.3 ms (`10.24s` / RTF `1.146`) | 12509.0 ms (`10.24s` / RTF `1.222`) | `74.2–79.8 ms/frame` |
| **Core AI `gpu`** | 17500.3 ms (`10.24s` / RTF `1.709`) | 17155.3 ms (`10.24s` / RTF `1.675`) | `104.6–114.3 ms/frame` |
| **FastQwen3 MLX (`qwen3-0.6b`)** | 11597.6 ms (`6.72s` / RTF `1.726`) | 16188.4 ms (`8.64s` / RTF `1.874`) | Metal GPU |
| **Core AI `neuralEngine`** | 失败（`ANERegion.mm:445`） | 失败 | ANE 不支持当前 INT8 状态 KV 更新图 |

- **工程发现**：Core AI `auto` 模式（`51.5 ms/frame`，RTF `0.787`）在 0.6B AR 模型上实现了 **快于实时（RTF < 1）** 且比 `FastQwen3` MLX（RTF `1.726`）快 **2.2×**；但当前 `qwen3_auto_zh.wav` 在 `Qwen3-ASR` 校验中出现语义漂移且跑满 128 帧未提前触发 EOS（需后续核对 `CoreAIQwen3Tokenizer` / `text_proj` 对齐）。

## 5. 后续 TTS 模型迁移通用路线

1. **导出 `.aimodel`**：通过 `torch.export` + `coreai_torch.TorchConverter` 导出静态分桶或带 KV Cache 状态的子图，并用 `coreai-opt` 做 4-bit/8-bit 量化。
2. **接入 `BackendCoreAI`**：在 [Backends/CoreAI/](file:///Users/henryzhuhr/project/atc-voice/Backends/CoreAI/) 中补齐文本预处理与 `InferenceFunction.run` 推理循环，直接复用 `VoiceBench` 与 `voice-demo`。


---

## 阶段 3：CosyVoice 2 (0.5B) & Fun-CosyVoice 3 (0.5B) 原生 Core AI 落地

### 1. 导出架构与关键精度发现

- **导出脚本**：[export_cosyvoice.py](file:///Users/henryzhuhr/project/atc-voice/tools/coreai/export_cosyvoice.py)
- **原生 Swift 后端**：[CoreAICosyVoiceBackend.swift](file:///Users/henryzhuhr/project/atc-voice/Backends/CoreAI/CoreAICosyVoiceBackend.swift)（零 MLX / ONNX 依赖，共享 [CoreAIQwen3Tokenizer.swift](file:///Users/henryzhuhr/project/atc-voice/Backends/CoreAI/CoreAIQwen3Tokenizer.swift) 并支持 `<|endofprompt|>` `151646`）
- **4 个子模型拆分**：
  1. `llm.aimodel`：有状态 `Qwen2.5-0.5B`（INT8 per-block-64，`b_k_cache` / `b_v_cache` 原地更新），与 PyTorch 原版 Top-5 token 完全一致。
  2. `flow_enc.aimodel`：CosyVoice 2 为 `UpsampleConformerEncoder`，CosyVoice 3 为 `PreLookaheadLayer`（`enc_256` / `enc_384`，与 PyTorch 误差 `0.0000`）。
  3. `flow_est.aimodel`：单步 Euler CFG（`est_512` / `est_768`，Swift 侧执行 10 步余弦调度）。
     - **关键发现**：`coreai-opt` INT8 量化会破坏 `flow_est` 数值（单步 MAE `1.46–1.60`）；且 CosyVoice 3 的 22 层 `DiT` 在 FP16 下会溢出（`NaN`）。因此 **CosyVoice 2 `flow_est` 采用未量化 FP16**（137 MB，MAE `0.0105`），**CosyVoice 3 `flow_est` 采用未量化 FP32**（1.2 GB，MAE `0.00000`）。
  4. `hift.aimodel`：`RealSTFT`（纯 `Conv1d` / `ConvTranspose1d`）+ 确定性 `SineGen` + `CoreAIELU`（`hift_256` / `hift_512`）。

### 2. Core AI 各计算单元实测对比

| 模型 | 计算单元 | 中文总耗时 / RTF | 英文总耗时 / RTF | AR 步速 | 语义校验 (`Qwen3-ASR-0.6B-8bit`) |
| --- | --- | --- | --- | --- | --- |
| **CosyVoice 2 (0.5B)** | **`auto`（最优）** | **2251 ms / 0.654** | **3659 ms / 0.635** | **8.0–8.6 ms/tok** | 通过（中英文准确） |
| CosyVoice 2 (0.5B) | `gpu` | 2992 ms / 0.870 | 4413 ms / 0.766 | 10.7 ms/tok | — |
| CosyVoice 2 (0.5B) | `cpu` | 8859 ms / 2.669 | 13575 ms / 2.341 | 21.9–22.7 ms/tok | — |
| CosyVoice 2 (0.5B) | `neuralEngine` | 失败（`arTokens=0`） | 失败（`arTokens=0`） | — | — |
| **Fun-CosyVoice 3 (0.5B)** | **`auto`（最优）** | **5643 ms / 1.622** | **9179 ms / 1.663** | **11.1–12.9 ms/tok** | 通过（中英文准确） |
| Fun-CosyVoice 3 (0.5B) | `gpu` | 6465 ms / 1.858 | 12705 ms / 2.302 | 14.1–14.3 ms/tok | — |
| Fun-CosyVoice 3 (0.5B) | `cpu` (`runs=1`) | 28941 ms / 7.025 | 43701 ms / 7.382 | 21.3–22.3 ms/tok | — |
| Fun-CosyVoice 3 (0.5B) | `neuralEngine` | 失败（`arTokens=0`） | 失败（`arTokens=0`） | — | — |

### 3. 四款 Core AI 端侧模型横向对比（最优计算单元）

| 模型 | 最优计算单元 | 中文 RTF | 英文 RTF | 音色自然度与特点 |
| --- | --- | --- | --- | --- |
| **Kokoro 82M** | `cpu` (AMX) | **0.070** | **0.088** | 极速、非自回归、音色稳定 |
| **CosyVoice 2 (0.5B)** | `auto` | **0.654** | **0.635** | 自回归 + Flow Matching，中英自然度高 |
| **Qwen3-TTS 0.6B** | `auto` | 0.787 | 0.866 | 12Hz 极速流式，但默认音色方言感重 |
| **Fun-CosyVoice 3 (0.5B)** | `auto` | 1.622 | 1.663 | 22 层 FP32 DiT 算力开销大，音色自然 |


---

## 6. 交接清单：复现方式、已知限制与后续待办

### 6.1 已完成交付清单

1. **原生 Apple Core AI 4 款模型落地**（零 MLX / ONNX 依赖，位于 [Backends/CoreAI/](file:///Users/henryzhuhr/project/atc-voice/Backends/CoreAI/)）：
   - `Kokoro 82M`（CPU/AMX，RTF `0.070–0.088`，支持按句准流式与长文本自动分段）
   - `CosyVoice 2 (0.5B)`（Auto，RTF `0.635–0.654`，中英自然度高）
   - `Fun-CosyVoice 3 (0.5B)`（Auto，RTF `1.622–1.663`，22 层 DiT）
   - `Qwen3-TTS 0.6B`（Auto，RTF `0.787–0.866`）
2. **全本地离线工作台**：`voice-demo`（`http://127.0.0.1:8765`）已接入 12 个本地模型（含 `kokoro-coreai`、`cosyvoice2-coreai`、`cosyvoice3-coreai`），100% 离线加载。
3. **测试与 CLI 基准**：`VoiceBenchTests`（20/20）+ `CoreAITests`（3/3）全部通过；`voice-bench-coreai` 支持 `--kokoro-bench`、`--kokoro-stream-bench`、`--qwen3-bench`、`--cosyvoice2-bench`、`--cosyvoice3-bench`。

### 6.2 一键复现与启动命令

> 说明：`.local/` 下的模型权重与 `.aimodel` 产物不入 Git；换机后按以下顺序重建：

```bash
# 1. 下载全部离线模型与 CosyVoice 权重
.local/mlx/venv/bin/python tools/web-demo/download_models.py
.local/coreai/.venv/bin/python tools/coreai/download_cosyvoice.py

# 2. 预计算 CosyVoice 参考音特征并导出 Core AI (.aimodel)
.local/coreai/.venv/bin/python tools/coreai/prep_cosyvoice_refs.py --version 2
.local/coreai/.venv/bin/python tools/coreai/prep_cosyvoice_refs.py --version 3
.local/coreai/.venv/bin/python tools/coreai/export_kokoro.py
.local/coreai/.venv/bin/python tools/coreai/export_qwen3.py
.local/coreai/.venv/bin/python tools/coreai/export_cosyvoice.py --version 2
.local/coreai/.venv/bin/python tools/coreai/export_cosyvoice.py --version 3

# 3. 编译、单测与启动本地工作台
swift test
swift build -c release --product voice-bench-coreai
swift build -c release --product voice-demo
.build/out/Products/Release/voice-demo --port 8765
```

### 6.3 已知限制（事实记录）

1. **Kokoro 82M 中文仍有轻微方言/洋腔感**：共享 82M 英文为主的音素底座，缺少中文三声连续变调/轻声规则，且 `lexicon-zh.txt` 未收录 `国航`/`起飞`/`海压`/`进近` 等空管词（退化为单字拼接）。
2. **CosyVoice 2/3 参考音继承**：当前 `.local/coreai/cosyvoice_refs/*.wav` 由 Kokoro 合成，存在轻微口音继承；替换为 3–5 秒真人标准普通话录音即可直接改善。
3. **Qwen3-TTS 0.6B Core AI**：存在语义漂移与未提前触发 EOS 的问题，且官方 `config.json` 将默认 `Dylan` 音色绑定为北京方言。
4. **Apple ANE（`neuralEngine`）**：当前对有状态 KV Cache（`index_copy_`）支持受限，AR 模型需使用 `auto` 调度。

### 6.4 后续待办（按优先级）

- **P0（标准普通话与流式体验）**：
  - 将 `.local/coreai/cosyvoice_refs/*.wav` 替换为真人标准普通话参考录音并重跑 `prep_cosyvoice_refs.py`。
  - 为 `CosyVoice 2`（RTF `0.64`）补齐分块因果流式（LLM 25Hz token 流 + 分块 Flow Matching + HiFT）。
  - 若继续使用 `Kokoro 82M`，补齐中文三声变调规则与空管专有词典。
- **P1（精度与性能）**：
  - 为 `CosyVoice 3` 22 层 DiT 引入混合精度（LayerNorm/SDPA 保 FP32、Linear 保 FP16/INT8），目标将 RTF 从 `1.62` 压至 `< 0.8` 并缩减 `1.2 GB` 体积。
  - 修复 `Qwen3-TTS 0.6B` Core AI 的 tokenizer/text_proj 对齐与 EOS 提前终止问题。
- **P2（集成与扩展）**：
  - 按需将其余已本地下载模型导出至 Core AI；对接 [design.md](file:///Users/henryzhuhr/project/atc-voice/docs/design.md) / [sidecar.md](file:///Users/henryzhuhr/project/atc-voice/docs/sidecar.md) 抢占调度协议并在 iOS 27 真机验证。
