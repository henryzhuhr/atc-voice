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
- **单元测试**：`VoiceBenchTests`（20/20）与 `CoreAITests`（2/2）全部通过。
- **端到端 `.aimodel` 冒烟实测**（[export_smoke_model.py](file:///Users/henryzhuhr/project/atc-voice/tools/coreai/export_smoke_model.py) 导出 24 kHz 音频合成图 `.local/coreai/smoke_audio.aimodel`）：

| 计算单元 (`--compute`) | AOT 特化耗时 (`specializeMs`) | 单次推理中位数 (`runMsMedian`) | 输出校验 (`2400` 样本) |
|---|---:|---:|---|
| `neuralEngine` | 88.10 ms | **0.370 ms** | `allFinite=true`, `peak=0.631` |
| `gpu` | 51.20 ms | 0.456 ms | `allFinite=true`, `peak=0.631` |
| `auto`（命中系统缓存） | **4.48 ms** | 0.448 ms | `allFinite=true`, `peak=0.631` |

## 3. 后续 TTS 模型迁移路线

1. **选定声线/模型**：确定最终采用的开源 TTS 模型（如 Kokoro 82M / CosyVoice2 / VoxCPM2）。
2. **导出 `.aimodel`**：通过 `torch.export` + `coreai_torch.TorchConverter` 导出静态/分块子图（含 KV Cache 状态输入），并用 `coreai-opt` 做 4-bit/8-bit 量化。
3. **接入 `CoreAISpeechBackend`**：在 [CoreAIModelRunner.swift](file:///Users/henryzhuhr/project/atc-voice/Backends/CoreAI/CoreAIModelRunner.swift) 中补齐该模型的文本预处理与 `InferenceFunction.run` 推理循环，即可直接复用现有 `VoiceBench` 与游戏侧流式播放链路。
