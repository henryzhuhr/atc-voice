# 在新 Mac 上重建语音实验

[环境准备](SETUP.md) · [选声和验收标准](../../docs/kokoro-voices.md) · [本机试听与工作台](../../docs/kokoro-voices.md#只用两套本地权重) · [固定轮测量](../bench/README.md)

从仓库根目录逐行执行。每行成功后再继续。无需复制旧设备的隐藏目录。旧录音、成绩和优化器快照不随模型下载。

```bash
uv sync --locked
uv run atc setup
uv run atc test
uv run atc models download
uv run atc models convert
uv run atc models verify
uv run atc build
uv run atc benchmark --run first
uv run atc demo
```

- `uv sync --locked` 准备 Python 环境，`setup` 检查系统并解析 Swift 依赖。`models download` 只获取两套指定模型与英文词典。按清单中的仓库、提交、文件长度和 SHA-256 校验。优先链接匹配的 Hugging Face 缓存，保留链接目标。下载中断可重跑，遇到同名异内容时先保留文件并检查差异。
- `models convert` 离线处理。Kokoro 将 FP32 源权重的 548 个张量和 103 张声线表转为 safetensors，配上仓库内的中文及补充词典。校验后发布到 `.local/kokoro-voices/v11`，清理暂存的源文件，保留共享缓存。Qwen 使用上游 CustomVoice 8-bit 权重与语音编解码器，按固定规则生成文本分词器，不重复量化。目录在 `.local/mlxswift/models/`。
- 两套模型转换时都会生成 Swift MLX 读取的 `snapshot.json`。`models verify` 要求其中的仓库和修订与清单一致。旧目录若只缺这个文件，先执行对应的 `models convert --model kokoro` 或 `models convert --model qwen`。已有版本冲突时保留原件并停止。
- `models download`、`models convert`、`models verify` 和 `benchmark` 可分别加 `--model kokoro` 或 `--model qwen`。仅有一个模型时只测试对应配置。`uv run atc coreai` 可选，另导出 Kokoro 的两张掩码图到 `.local/kokoro-voices/v11-coreai`，增加磁盘占用，不影响默认 MLX 路径。
- `build` 串行构建三个 Release 程序并检查 Metal 库。`benchmark` 用 Z1 和 E1 各跑一次，不预热，输出在 `results/kokoro-voices/bench/`，仅检查通路。`demo` 启动[本机工作台](http://127.0.0.1:8765)，用 Ctrl-C 退出。

**验证范围**　已在原设备离线核对两套现有产物，在空目录通过本机缓存重建 Qwen 分词器和语料，并用小张量测试转换。M1 Pro 已完成[双模型冷下载、断点续传、复用、转换与离线校验](../../docs/benchmark-results.md#m1-pro-冷启动复现)。Core AI 导出、重新编译和实机推理仍待低负载复核。

## 离线检查

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
uv run atc models verify
uv run python tools/voices/guard.py --strict
```

校验通过只证明文件与清单一致。离线测试覆盖模拟下载、损坏拒绝、转换、保护和优化器恢复。

仅 `models download` 使用 [guard.py](guard.py) 的基础保护，后台低优先级运行，检查热状态、内存压力、磁盘和低电量，不要求 CPU、GPU 和系统负载空闲。转换、构建、试听、语料准备、评测、训练和 Core AI 导出继续启用 `--strict`。两种模式的进程树 RSS 和物理占用上限均为 4096 MiB。接电并检查[负载条件](../../docs/kokoro-voices.md#暂停位置与下一步)。每次限时 30 分钟。保护器退出码 125 表示未获准启动，124 表示运行中停止。查看 `results/kokoro-voices/env/` 下对应日志。连续超限就暂停，勿循环重试。

## 新建训练与续训

先完成 Kokoro 转换和构建。以下命令用预设声线合成参考音，默认 CPU、目标 `zf_099`、模式 `acoustic`。运行名用字母、数字和下划线，每轮换新名称。

```bash
uv run atc corpus
uv run atc controls --run base
uv run atc train --run fit50 --controls base --steps 50
uv run atc train --run fit100 --controls base --resume fit50 --steps 100
```

`corpus` 封存开发和留出语料，准备 12 条开发题及 1316 条拟合题的音素。已有输入冲突时停止。保留留出题直到正式选声。训练每 10 步保存一次，`--steps` 为累计目标步数。恢复需保留原运行目录、日志、对照和输入，校验设置和数据摘要。使用 MPS 时对照和训练均加 `--device mps`，另开一组名称。换机没有快照时从头建立对照。

复核第二个合成目标时，先用 `uv run atc controls --run second --target zm_100` 建立独立对照。训练示例为 `uv run atc train --run second_delta_1931 --controls second --target zm_100 --mode delta --seed 1931 --steps 50`。每组分别使用 `20261227`、`1931`、`7149`，每次更换运行名。`--seconds 10|60|300` 指拟合参考音的目标秒数，`--languages ZE|Z|E` 分别选择双语、中文或英文。默认双语 10 秒。续训时保持模式、目标、设备、种子和参考设置一致，资源限制不变。

## 插值和原生重载

先完成[语料准备](#新建训练与续训)中的 `uv run atc corpus`。以下高级操作使用本轮合成对照的两个基表。先确认 `voice-bench-mlx` 与当前源码匹配。本轮使用的旧二进制拒绝 `voices_dir`。重载时改用临时目录链接原权重并展开声线表，逐行检查实际输入。当前 [native.py](native.py) 对非官方声线使用 `voices_dir`，新参数仍需重建后实测。如出现未知选项错误，先核对构建，避免误用默认声线。

```bash
uv run python tools/voices/blend.py v11 zf_008 zm_010 examplepair
uv run python tools/voices/guard.py --strict --out results/kokoro-voices/env/example_mix.jsonl --seconds 240 --mib 3072 \
  .venv/bin/python tools/voices/native.py example_mix zf_008 examplepair_128_3 examplepair_256_2 zm_010 --ids Z1,E1,Z2,E2,C1,C2
```

名字末两项代表参与混合的维度和四分位步数。步数 2 表示各占一半，`128_3` 表示前半取 75% 第二位、后半保留第一位。只在临时目录展开声线表，原始 103 张表保持不变。每个声线启动一个新进程，复用同一主权重，检查音素编号、实际取行、向量摘要、帧数和 WAV 格式。结果索引在 `quality/`，逐句音频和计时在 `bench/`。不传 `--ids` 时读完整 12 道开发题。这里跳过预热，只验证输出。

## 冻结主模型的合成对照

按[新建训练与续训](#新建训练与续训)建立合成对照并完成 `fit50`。若要单独诊断梯度，在训练前运行下面的第一条命令。第二条命令在训练完成后验证拟合声线。两项检查都需要已准备的音素，每次使用新的日志名和输出名。

```bash
uv run python tools/voices/guard.py --strict --out results/kokoro-voices/env/example_grad.jsonl --seconds 1200 --mib 4096 \
  .venv/bin/python tools/voices/features.py v11 zf_001 cpu example_grad
uv run python tools/voices/guard.py --strict --out results/kokoro-voices/env/example_check.jsonl --seconds 240 --mib 3072 \
  .venv/bin/python tools/voices/native.py example_check fit50 --ids Z1,E1
```

`acoustic` 只训练前 128 维偏移，`shared` 训练整张表共用的 256 维向量，`delta` 训练共用的 256 维偏移。三种方式都以一个小向量作为推理产物，续训另需优化器快照和日志。结果在 `adapt/<名称>/`。先看 `result.json` 的 `best_step`、两种语言的距离和模型摘要。最佳步为零代表未超过初值。实际拟合时长按整句累计，单列中英两轨，未把验证语音计入录音量。

这里的代理指标比较 80 个对数梅尔频带的均值与标准差。用每语 5 道开发短题对每语 4 条独立合成参考求全配对余弦距离，再对两语等权平均。该指标会受文本与语速影响，只检验算法流程。没有运行 WavLM 和说话人验证，没有真人适配或人类听辨结论。详见[正式验收条件](../../docs/kokoro-voices.md#验收标准)。

## 本机检查点与恢复限制

以下路径相对 `results/kokoro-voices/`，均为本机生成物。Git 只提供工具、[对照结果与实验设置](../../docs/kokoro-voices.md#插值与冻结训练的比较)。换机缺少快照时，从已有合规资源另建对照，不能将新运行标为旧任务续训。

| 要复核的内容 | 从哪里查 |
| --- | --- |
| 主权重与输入 | `.local/kokoro-voices/v11/assets.json`（相对仓库根目录）、`inputs/sealed.json`、`inputs/fit-groups.json`、`quality/resume_inputs_01.json` |
| 基表、插值与目标 | `adapt/resume_ctrl_f_j/controls.json`、`voice/rcblendf-blend.json` |
| 50 步拟合 | `adapt/` 下的 `resume_fit_a128_03`、`resume_fit_d256_01`、`resume_fit_s256_01`，各含 `result.json`、`vector.npy`、`training.jsonl` |
| 重载和电台效果 | `quality/resume_native_7x6.json`、`quality/recovery_samples-sources.json`、`quality/resume_spectral_c.json`、`quality/resume_vhf150_c.json`、`quality/resume_vhf_transitions.json` |
| 资源与中断 | `quality/resume_guard_summary.json` 含两份快照的 SHA-256 和采样汇总。两次中断详见 `env/rfit128_150.jsonl`、`env/rpace128_100.jsonl` |

[adapt.py](adapt.py) 通过 `--resume` 恢复，单独的 `vector.npy` 缺少优化器状态。旧实验使用的非重入激活检查点已纳入 MPS 路径。旧快照需要原机的汇总清单和第 60 步对照。只在满足负载条件后运行以下命令，重放失败即停。

```bash
uv run atc train --device mps --run replay100 --controls resume_ctrl_f_j --resume resume_fit_a128_03 --check-replay rfit128_150 --steps 100
```

恢复前核对权重、模型状态摘要、拟合顺序、目标、基表和训练设置。使用 `adapt/resume_fit_a128_03/progress_050.npz` 的 `step`、`vector`、`exp_avg`、`exp_avg_sq`，按种子重建前 50 步抽样顺序并与日志核对。重放第 51–60 步，与 `adapt/rfit128_150/progress_060.npz` 逐项比较，记录最大绝对差。两份文件的 SHA-256 分别以 `58bf0be53b26`、`59caec6ddf69` 开头，核验以汇总中的完整值为准。若无法重建保护、重算和恢复条件，或重放不一致，停在第 50 步，不拼接中断轮的成绩。
