# 在新 Mac 上准备语音工具

[重建模型、试听与续训](README.md) · [项目入口](../../README.md)

使用 Apple Silicon 原生 arm64 终端、macOS 27 或更高版本、完整 Xcode 和 macOS 27 或更新 SDK。另需 Metal Toolchain、Git、curl 和 uv。已核对的工具版本为 Xcode 27.3、Swift 6.4.4 和 uv 0.11.16。所有命令从仓库根目录执行。

## 准备 Python 和 Swift

```bash
uv sync --locked
uv run atc --help
uv run atc doctor
uv run atc setup
uv run atc test
```

1. uv 根据 [.python-version](../../.python-version) 选择 Python 3.12，按 [uv.lock](../../uv.lock) 同步项目根目录的 `.venv`。无需激活环境或复制旧设备的解释器。脚本通过当前解释器启动子进程。锁文件过期时先核对 [pyproject.toml](../../pyproject.toml) 和分支版本。
2. `setup` 先执行 `doctor`，再准备 [Package.swift](../../Package.swift) 声明的本地 argmax 依赖并通过 SwiftPM 解析 [Package.resolved](../../Package.resolved)。[setup.sh](setup.sh) 固定本地包的 Git 提交，已有检出版本不符或受跟踪文件有修改时拒绝覆盖。此步骤不获取模型权重。
3. 单独检查工具链用 `uv run atc doctor`。它会实际运行 `xcrun --sdk macosx metal --version`。仅能找到启动器路径时仍可能缺少编译器。选好完整 Xcode 后，如提示缺少 Metal Toolchain，执行 `xcodebuild -downloadComponent MetalToolchain`，完成后重跑 `doctor`。设备信息只用于诊断，重任务另有[负载保护](README.md#离线检查)。
4. `uv run atc test` 运行 Python 离线测试。Swift 原生测试用 `swift test -j 1`。直接运行 SwiftPM 不经过负载保护，请先确认设备空闲。构建工作台和评测程序用 `uv run atc build`，它在保护器下串行调用 SwiftPM，使用 Swift Build 生成 Release 产物，并检查 Metal 库的 MTLB 文件头。验证推理另见[模型重建流程](README.md)。

## 按需运行历史工具

默认环境只服务当前模型工作流。其他 Python 工具通过 uv 的可选依赖组运行，例子见[CPU 预筛](../cpu/README.md)、[语音复核](../review/README.md)和[历史 Core AI 导出](../../docs/coreai-migration.md#准备源码与依赖)。历史实验所需的第三方源码、模型和录音需另行准备。

| 用途 | 运行方式 |
| --- | --- |
| sherpa-onnx CPU 预筛 | `uv run --extra cpu python tools/cpu/prescreen.py --help` |
| MLX 识别、复听 | `uv run --extra review python tools/review/asr_screen.py --help` |
| 历史导出、声纹复核 | `uv run --extra coreai python tools/coreai/export_qwen3.py --help` |

`review` 需要 Transformers 5，`coreai` 使用 4.51.3。两者在锁文件中分别解析，不可同时启用。等前一个任务退出后再切换。用 `uv sync --locked` 恢复默认环境。默认 Kokoro 导出命令 `uv run atc coreai` 已包含所需依赖。

## 维护依赖

在 pyproject.toml 修改依赖后运行 `uv lock`，一起审查并提交配置和锁文件。用 `uv lock --check` 检查一致性。若更换 PyTorch 或 safetensors，重新核对转换结果和张量摘要。模型来源和校验值由[模型清单](models.lock.json)单独管理。
