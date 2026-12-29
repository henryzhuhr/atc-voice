# Apple Core AI 迁移说明（macOS 27+ / iOS 27+）

已将项目最低部署平台升级至 **`macOS 27.0 / iOS 27.0`**，不再兼容老版本系统，并打通了 **PyTorch → `coreai-torch` → `.aimodel` → Swift `CoreAI`** 全链路。

> **这是首轮移植记录。** 下表使用早期权重、单句和当时的程序。Qwen3 旧图遗漏注意力权重，CosyVoice 参考音与目标同文，设备名只代表请求偏好。选配置请看[新版同语料实测](benchmark-results.md)，复跑请用[当前工具说明](../tools/bench/README.md)。

## 1. 工程与框架变更

- [Package.swift](../Package.swift)：`platforms` 提升至 `[.macOS("27.0"), .iOS("27.0")]`，新增：
  - `BackendCoreAI`（[CoreAIHardware.swift](../Backends/CoreAI/CoreAIHardware.swift)、[CoreAIModelRunner.swift](../Backends/CoreAI/CoreAIModelRunner.swift)）
  - `voice-bench-coreai`（[Backends/CoreAICLI/main.swift](../Backends/CoreAICLI/main.swift)）
  - `CoreAITests`（[Tests/CoreAITests/CoreAITests.swift](../Tests/CoreAITests/CoreAITests.swift)）
- 历史 Python 转换环境使用的版本如下，复跑时用 `uv run --extra coreai python`（`torch 2.16.0` + `coreai-core 1.0.0` + `coreai-torch 0.4.4` + `coreai-opt 0.6.0`）。

## 2. 移植初期的本机验证

- **设备架构**：`h17g`（`macOS 27.3.0`），可用计算单元：`cpu`、`gpu`、`neuralEngine`。
- **单元测试**：`VoiceBenchTests`（20/20）与 `CoreAITests`（3/3）全部通过。
- **端到端 `.aimodel` 冒烟实测**（[export_smoke_model.py](../tools/coreai/export_smoke_model.py) 导出 24 kHz 音频合成图 `.local/coreai/smoke_audio.aimodel`）：

| 计算单元 (`--compute`) | AOT 特化耗时 (`specializeMs`) | 单次推理中位数 (`runMsMedian`) | 输出校验 (`2400` 样本) |
|---|---:|---:|---|
| `neuralEngine` | 88.10 ms | **0.370 ms** | `allFinite=true`, `peak=0.631` |
| `gpu` | 51.20 ms | 0.456 ms | `allFinite=true`, `peak=0.631` |
| `auto`（命中系统缓存） | **4.48 ms** | 0.448 ms | `allFinite=true`, `peak=0.631` |

## 3. 九模型早期试听记录

以下是早期试听意见。新一轮按[三个模型的实验矩阵](benchmark.md#三个模型的实验矩阵)独立评估每个模型，以下意见不能代替盲听或限定入围资格。

- **当时的速度候选**：**Kokoro 82M**（`kokoro-82m` / `kokoro-onnx`）。词典修复中文四声后，普通话与美/英式英文发音干净、无方言/播音腔干扰，体积仅约 360 MB，MLX GPU 实测 RTF `0.07–0.12`（整句 400–530 ms），且音素驱动对 ATC 呼号、跑道号（`09` → 洞九 / zero niner）可用词典指定，实际发音需听辨。
- **待复核声线**：**Qwen3-TTS（0.6B）** 方言感与新闻播音腔过重，且英文数字混读易出错。
- **纯英文模型**：`Chatterbox-TTS-fp16` 词表仅含 704 个英文/拉丁 BPE token，`Orpheus 3B` 主打英文多口音。
- **统一 Core AI 端侧落地计划**：所有候选模型均将逐步迁移至 Apple Core AI（`.aimodel` + `ANE / GPU / CPU`），在同一套 Swift `BackendCoreAI` 基准下实测端侧性能。

## 4. 首轮 Core AI 移植与冒烟结果

| 模型 | 参数量 / 架构 | Core AI 导出策略 | 首轮进度 | 计算偏好与旧 RTF |
| :--- | :--- | :--- | :--- | :--- |
| **Kokoro 82M** | 82M · PL-BERT + BiLSTM + iSTFTNet（非自回归） | Encoder/Decoder 双多入口 `.aimodel` 分桶 + 实数 STFT/ISTFT + 按句准流式 | **完成冒烟** | `CPU 0.070–0.088 / ANE 0.321 / GPU 0.411–0.478` |
| **Qwen3-TTS 0.6B** | 0.6B · AR Talker + Code2Wav | KV Cache 状态图 + `coreai-opt` INT8 per-block-64 | **旧图失效** | `Auto 0.787–0.866 / CPU 1.146–1.222 / GPU 1.675–1.709` |
| **CosyVoice 2 (0.5B)** | 0.5B · Qwen2.5 + 因果 Flow Matching | 有状态 LM (INT8) + FlowEnc + 未量化 FP16 FlowEst + HiFT | **完成冒烟** | `Auto 0.635–0.654 / GPU 0.766–0.870 / CPU 2.341–2.669` |
| **Fun-CosyVoice 3 (0.5B)** | 0.5B · Qwen2.5 + 22 层 DiT | 有状态 LM (INT8) + PreLookahead + 未量化 FP32 DiT + CausalHiFT | **完成冒烟** | `Auto 1.622–1.663 / GPU 1.858–2.302 / CPU 7.025–7.382` |

### 4.1 Phase 1 实测：Kokoro 82M（Apple Core AI vs MLX vs ONNX）

测试句：中文 `"国航幺两三四，跑道洞九左，可以起飞。"`（`zm_yunxi`）、英文 `"Air China one two three four, runway zero niner left, cleared for takeoff."`（`am_michael`），5 轮取中位数（已预热）：

| 运行时 / 计算单元 | 中文耗时 (时长 / RTF) | 英文耗时 (时长 / RTF) | 备注 |
| :--- | :--- | :--- | :--- |
| **Core AI `cpu`** | **207.9 ms** (`2.98s` / **RTF 0.070**) | **456.8 ms** (`5.18s` / **RTF 0.088**) | `enc 22.7ms + dec 184.9ms`（最优） |
| **MLX GPU (`kokoro-82m`，目录标为 bf16)** | 439.4 ms (`4.38s` / RTF `0.100`) | 569.4 ms (`5.90s` / RTF `0.097`) | Metal GPU |
| **Core AI `neuralEngine`** | 957.4 ms (`2.98s` / RTF `0.322`) | 1659.8 ms (`5.18s` / RTF `0.321`) | 请求 ANE |
| **Core AI `auto`** | 1134.2 ms (`2.98s` / RTF `0.381`) | 2536.0 ms (`5.18s` / RTF `0.490`) | 自动调度 |
| **Core AI `gpu`** | 1223.8 ms (`2.98s` / RTF `0.411`) | 2474.5 ms (`5.18s` / RTF `0.478`) | Core AI GPU |
| **ONNX CPU (`kokoro-onnx` int8)** | 5302.7 ms (`3.67s` / RTF `1.444`) | 4323.9 ms (`4.74s` / RTF `0.912`) | `sherpa-onnx` |

- **ASR 可懂度校验**（`Qwen3-ASR-0.6B-8bit`）：Core AI `cpu` 与 `neuralEngine` 输出均完整识别为 `"国航幺两三四，跑道动九左，可以起飞。"` 与 `"Air China 1234, Runway 09R left, cleared for takeoff."`。
- 旧版导出将 LSTM 展开为大量顺序算子，CPU 偏好的实测等待时间最短。旧记录无法证明某条指令集或具体硬件单元参与。

#### 4.1.1 Kokoro 按句准流式与静音裁剪

- **实现位置**：[CoreAIKokoroBackend.swift](../Backends/CoreAI/CoreAIKokoroBackend.swift)（`CoreAIKokoroClauseSplitter` + `synthesizeStream` + `trimAndPadClause`）。
- **设计要点**：按完整句号/问号/感叹号/换行切分（保留 `118.1` 等小数，仅在无句号超 40 字时才按软标点兜底），并裁剪每句首尾 `<BOS>`/`<EOS>` 约 `420 ms` 冗余静音（保留 `20 ms` 起音 + `5 ms` 淡入淡出，句间补 `180 ms` 自然停顿），彻底避免按逗号切分导致的 `930 ms` 断层静音。
- **实测结果（`cpu` 5 轮中位数）**：`zh`（单句 2.43s）耗时 `269.8 ms`（RTF `0.111`），`zh_long`（两句 8.57s）耗时 `1282.2 ms`（RTF `0.150`，句间停顿均在 `50–240 ms`），`Qwen3-ASR-0.6B-8bit` 校验全部通过。

### 4.2 Phase 2 实测：Qwen3-TTS 0.6B（Apple Core AI vs FastQwen3 MLX）

测试句：中文 `"国航幺两三四，跑道洞九左，可以起飞。"`（`Uncle_Fu`）、英文 `"Air China one two three four, runway zero niner left, cleared for takeoff."`（`Ryan`），预热后 3 轮取中位数：

| 运行时 / 计算单元 | 中文耗时 (时长 / RTF) | 英文耗时 (时长 / RTF) | 每帧 AR 耗时 / 备注 |
| :--- | :--- | :--- | :--- |
| **Core AI `auto`** | **8056.5 ms** (`10.24s` / **RTF 0.787**) | **8867.1 ms** (`10.24s` / **RTF 0.866**) | `51.5–52.6 ms/frame` |
| **Core AI `cpu`** | 11739.3 ms (`10.24s` / RTF `1.146`) | 12509.0 ms (`10.24s` / RTF `1.222`) | `74.2–79.8 ms/frame` |
| **Core AI `gpu`** | 17500.3 ms (`10.24s` / RTF `1.709`) | 17155.3 ms (`10.24s` / RTF `1.675`) | `104.6–114.3 ms/frame` |
| **FastQwen3 MLX (`qwen3-0.6b`)** | 11597.6 ms (`6.72s` / RTF `1.726`) | 16188.4 ms (`8.64s` / RTF `1.874`) | Metal GPU |
| **Core AI `neuralEngine`** | 失败（`ANERegion.mm:445`） | 失败 | 本次配置执行失败，归因未确认 |

- **已排除的速度比较。** 这两条 Core AI 音频均长 10.24 秒，恰好达到旧版 128 帧上限。旧图无法证明正确完成句子。撤销基于这些数据对 MLX 的倍速判断。

## 5. 后续 TTS 模型迁移通用路线

1. **导出 `.aimodel`**：通过 `torch.export` + `coreai_torch.TorchConverter` 导出静态分桶或带 KV Cache 状态的子图，并用 `coreai-opt` 做 4-bit/8-bit 量化。
2. **接入 `BackendCoreAI`**：在 [Backends/CoreAI/](../Backends/CoreAI/) 中补齐文本预处理与 `InferenceFunction.run` 推理循环，直接复用 `VoiceBench` 与 `voice-demo`。


---

## 阶段 3：CosyVoice 2 (0.5B) & Fun-CosyVoice 3 (0.5B) 原生 Core AI 落地

### 1. 导出架构与关键精度发现

- **导出脚本**：[export_cosyvoice.py](../tools/coreai/export_cosyvoice.py)
- **原生 Swift 后端**：[CoreAICosyVoiceBackend.swift](../Backends/CoreAI/CoreAICosyVoiceBackend.swift)（零 MLX / ONNX 依赖，共享 [CoreAIQwen3Tokenizer.swift](../Backends/CoreAI/CoreAIQwen3Tokenizer.swift) 并支持 `<|endofprompt|>` `151646`）
- **4 个子模型拆分**：
  1. `llm.aimodel`：有状态 `Qwen2.5-0.5B`（INT8 per-block-64，`b_k_cache` / `b_v_cache` 原地更新），与 PyTorch 原版 Top-5 token 完全一致。
  2. `flow_enc.aimodel`：CosyVoice 2 为 `UpsampleConformerEncoder`，CosyVoice 3 为 `PreLookaheadLayer`（`enc_256` / `enc_384`，与 PyTorch 误差 `0.0000`）。
  3. `flow_est.aimodel`：单步 Euler CFG（`est_512` / `est_768`，Swift 侧执行 10 步余弦调度）。
     - **关键发现**：`coreai-opt` INT8 量化会破坏 `flow_est` 数值（单步 MAE `1.46–1.60`）；且 CosyVoice 3 的 22 层 `DiT` 在 FP16 下会溢出（`NaN`）。因此 **CosyVoice 2 `flow_est` 采用未量化 FP16**（137 MB，MAE `0.0105`），**CosyVoice 3 `flow_est` 采用未量化 FP32**（1.2 GB，MAE `0.00000`）。
  4. `hift.aimodel`：`RealSTFT`（纯 `Conv1d` / `ConvTranspose1d`）+ 确定性 `SineGen` + `CoreAIELU`（`hift_256` / `hift_512`）。

### 2. Core AI 各计算单元实测对比

初次转换使用的两条测试句与各自参考转写相同，且中英选择不同参考。表内 ASR 通过仅覆盖原句，不代表新指令、双语同声线或真人克隆已通过。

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
| **Kokoro 82M** | `cpu` | **0.070** | **0.088** | 极速、非自回归、音色稳定 |
| **CosyVoice 2 (0.5B)** | `auto` | **0.654** | **0.635** | 自回归 + Flow Matching，中英自然度高 |
| **Qwen3-TTS 0.6B** | `auto` | 0.787 | 0.866 | 旧图未确认 EOS，限故障复现 |
| **Fun-CosyVoice 3 (0.5B)** | `auto` | 1.622 | 1.663 | 22 层 FP32 DiT 算力开销大，音色自然 |


---

## 6. 交接清单：复现方式、已知限制与后续待办

### 6.1 首轮交付范围

1. **原生 Apple Core AI 4 款模型落地**（零 MLX / ONNX 依赖，位于 [Backends/CoreAI/](../Backends/CoreAI/)）：
   - `Kokoro 82M`（CPU，RTF `0.070–0.088`，支持按句准流式与长文本自动分段）
   - `CosyVoice 2 (0.5B)`（Auto，RTF `0.635–0.654`，中英自然度高）
   - `Fun-CosyVoice 3 (0.5B)`（Auto，RTF `1.622–1.663`，22 层 DiT）
   - `Qwen3-TTS 0.6B`（Auto，RTF `0.787–0.866`）
2. **全本地离线工作台**：`voice-demo`（`http://127.0.0.1:8765`）已接入 12 个本地模型（含 `kokoro-coreai`、`cosyvoice2-coreai`、`cosyvoice3-coreai`），运行需要预备本地资源和缓存。界面中的 Qwen3 使用 MLX，Core AI 版本从基准命令行调用。
3. **测试与 CLI 基准**：`VoiceBenchTests`（20/20）+ `CoreAITests`（3/3）全部通过；`voice-bench-coreai` 支持 `--kokoro-bench`、`--kokoro-stream-bench`、`--qwen3-bench`、`--cosyvoice2-bench`、`--cosyvoice3-bench`。

### 6.2 首轮多模型环境的历史复现

**只用 Kokoro v1.1-zh 和 Qwen3-TTS 0.6B 时，请跳过本节。** 按[双模型流程](../tools/voices/README.md)下载、转换和校验即可。下面的命令用于研究历史版本，需另备磁盘空间，直接运行导出脚本不受 CLI 负载保护。建议在单独检出中逐项执行，避免覆盖旧图和参考特征。

#### 准备源码与依赖

从仓库根目录按[环境准备](../tools/voices/SETUP.md)完成初始化。CosyVoice 的 Python 源码和 Matcha-TTS 子模块需要单独获取。以下提交来自原实验设备的本地检出。目录已存在时先核对两个 HEAD，有改动时保留原目录并另建检出。

```bash
cv=.local/coreai/CosyVoice
mkdir -p .local/coreai
git clone --no-checkout https://github.com/FunAudioLLM/CosyVoice.git "$cv"
git -C "$cv" checkout --detach 06becc8476ae40d1cb9afe8143e7311e650a301c
git -C "$cv" submodule update --init -- third_party/Matcha-TTS
git -C "$cv" rev-parse HEAD
git -C "$cv/third_party/Matcha-TTS" rev-parse HEAD
uv run --locked --extra coreai python tools/coreai/prep_cosyvoice_refs.py --help
uv run --locked --extra coreai python tools/coreai/export_cosyvoice.py --help
```

第二个 HEAD 应为 `dd9105b34bf2be2230f4aa1e4769fb586a3c824e`。两条帮助命令可检查脚本导入和源码路径，不加载权重。已在隔离环境核对帮助入口，尚未从空目录完成整套历史导出。

#### 准备 CosyVoice 参考音

[权重下载脚本](../tools/coreai/download_cosyvoice.py)只准备推理文件。默认的三条 WAV 需自行准备。可在[工作台](kokoro-voices.md#只用两套本地权重)使用 Kokoro 预设声线逐条合成干声，点击“下载 WAV”，按脚本中的文件名重命名并放入 `.local/coreai/cosyvoice_refs/`。两条中文分别使用男声和女声，英文使用男声。文件名和逐字文本以[参考音脚本的 REFS](../tools/coreai/prep_cosyvoice_refs.py) 为准。复跑时记录声线、模型版本和 WAV 摘要。重新合成的音频只能用于流程复核，无法据此还原历史波形。

原参考音与测试句同文，禁止将这一组计入独立评测。正式实验另用[独立参考音流程](../tools/bench/README.md#复原权重与参考音)，提供授权录音或合成音、准确转写和独立输出目录。

```bash
uv run --extra coreai python tools/coreai/download_cosyvoice.py
uv run --extra coreai python tools/coreai/prep_cosyvoice_refs.py --version 2
uv run --extra coreai python tools/coreai/prep_cosyvoice_refs.py --version 3
```

在 `.local/coreai/cosyvoice2_refs/` 与 `.local/coreai/cosyvoice3_refs/` 逐声线检查 JSON 的 `wav_sha256`、`prompt_text` 和 `mel_len = 2 × token_len > 0`，并确认对应的 `.spk.bin`、`.tok.bin`、`.mel.bin` 非空。核对完成后再分别导出。

```bash
uv run --extra coreai python tools/coreai/export_cosyvoice.py --version 2
uv run --extra coreai python tools/coreai/export_cosyvoice.py --version 3
```

#### 其他历史模型

- **Qwen3-TTS** 使用[当前权重目录和分阶段导出命令](../tools/bench/README.md#复原权重与参考音)。旧工作台的批量下载脚本不包含这套权重。
- **旧 Kokoro** 的 [export_kokoro.py](../tools/coreai/export_kokoro.py) 默认读取 `.local/demo-models/kokoro-82m-bf16`。只有需要复跑旧版时才准备该目录并执行 `uv run --extra coreai python tools/coreai/export_kokoro.py`。原命令 `uv run python tools/web-demo/download_models.py` 会额外下载多套无关模型，部分文件写入用户缓存。上游分支可能变化，旧流程不能保证逐字节复现。

按[环境准备](../tools/voices/SETUP.md)构建和测试 Swift 程序。使用[基准入口](../tools/bench/README.md)显式指定历史模型与参考音目录。完成导出不会自动恢复旧版工作台的模型列表。

### 6.3 复测前需知道的限制

- 初始 Kokoro 词典缺少“国航”“起飞”“海压”“进近”等整词，可能退回单字。口音原因需用同一语料和声线对照验证。按句输出等到本句合成结束才返回首块。
- 初次 CosyVoice 使用 Kokoro 合成的参考音。换参考须同步真实转写并重建特征，不能预设替换后口音会消失。真人录音须核对克隆授权。
- Qwen3-TTS 0.6B 的 Core AI 路径曾出现语义漂移和未触发 EOS，不能以达到帧上限的音频给模型排名。MLX 和 Core ML 单列。
- 表中设备名是请求的计算偏好。KV 状态图失败原因、运算实际归属和能效收益需分开验证。
- “零 MLX / ONNX 依赖”仅指 Core AI 推理目标。工作台还使用 MLX 和 ONNX 路线，离线提取参考特征需要 ONNX Runtime。

后续对照顺序、优化分支、放行条件及失败处理统一见[完整实验计划](benchmark.md)。本轮仅做 macOS 实测。
