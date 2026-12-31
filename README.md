# atc-voice

为单机空管游戏设计中英双语语音。同一位管制员切换语言后，玩家仍要听清呼号、跑道方向和等待指令。游戏撤销许可后，旧语音不能重新响起。

**本机只保留 Kokoro v1.1-zh 和 Qwen3-TTS 0.6B CustomVoice 8-bit，每个系列一套 MLX 权重。** Kokoro 用于整句与多声线对照，Qwen3-TTS 用于流式播放。旧配置的成绩和录音保留作历史证据。当前没有配置通过动态起降许可的完整验收。iOS 仅做了设计审查。

- 从仓库根目录运行 `uv sync --locked` 和 `uv run atc --help`。Python 环境由 uv 管理，原生构建和测试由 Swift Package Manager 管理。
- [在新 Mac 上重建两套模型](tools/voices/README.md)从固定版本下载、转换并校验，无需复制旧机的模型目录。先核对[开发环境](tools/voices/SETUP.md)。
- [M1 Pro 冷启动复现](docs/benchmark-results.md#m1-pro-冷启动复现)单独记录新设备的环境与准入结果。[M5 历史短测](docs/benchmark-results.md#当前进度)保留两套模型的交付时间和 GPU 保护记录。
- [Kokoro 双语音色](docs/kokoro-voices.md#插值与冻结训练的比较)优先复听保留原节奏的插值。三种冻结方案均完成 50 步，尚未验证真人适配。[本机试听](docs/kokoro-voices.md#只用两套本地权重)可直接比较预设、拟合及电台效果，无需加载模型。
- [后续实验顺序](docs/benchmark.md#恢复后的实验顺序)说明何时继续、先补哪组数据，以及如何按[验收标准](docs/benchmark.md#指标口径与筛选目标)决定是否接入游戏。
- [玩家复诵、语义判停与全双工打断](docs/readback.md)是后续研究提案。先评估按键通话，再比较话术规则、Smart Turn 和 Jev 对误切与抢话的影响。
- [复跑手册](tools/bench/README.md)提供构建和测量方法。[Core AI 移植记录](docs/coreai-migration.md)保留早期结果和试听工作台的启动方法。

## 先验证两件事

**Mac 能否及时说完一条许可？** 以国航 1234 的起飞许可为例，字幕保留 `09L`，听者要能分别辨认“洞九左”和“Zero Niner Left”。先审校[六句样本和答案](docs/corpus.md#六句听辨答案)，核对模型和声线的使用条件，再按 [Mac 推理实验](docs/benchmark.md#实验顺序与放行条件)比较 MLX、轻量 CPU 和 Core ML。关键许可按整句完成时间与内容正确性判断。

**游戏是否需要实时合成？** 可以同时收集一局塔台事件。按[游戏需求与验收](docs/product.md)核对离线回放的覆盖率、时效和体积。若已满足需求，纯回放版即可进入发行验证。只有必播组合仍缺音且有适用的实测证据时，才评估动态语音。

[系统设计](docs/design.md)说明指令、频道、抢占和缓存的关系。若游戏选择独立推理进程，再看 [Sidecar 协议提案](docs/sidecar.md)。

## 许可

本仓库采用 [MIT 许可证](LICENSE)。模型、分词器、参考录音和生成语音的使用与分发条件需分别核对。
