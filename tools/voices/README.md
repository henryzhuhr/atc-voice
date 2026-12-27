# 用已有权重复核 Kokoro 声线

[选声和验收标准](../../docs/kokoro-voices.md) · [本机试听与工作台](../../docs/kokoro-voices.md#只用两套本地权重) · [固定轮测量](../bench/README.md)

从仓库根目录执行。使用现有 v1.1-zh 目录、Python 环境及 Swift 依赖。工具不会联网补模型。下文名称是示例。每次复跑换新名称，在前一轮完全退出后启动下一轮。只想查看已有结果时，直接打开[本机试听页](../../docs/kokoro-voices.md#只用两套本地权重)，无需构建或启动推理。

## 离线检查

```bash
P=.local/coreai/.venv/bin/python
R=results/kokoro-voices
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
"$P" -m unittest discover -s tools/voices
"$P" tools/voices/guard.py
```

单测只使用随机声线表。保护器读取 macOS 的热状态、供电、磁盘和内存压力。把重任务写在 `--mib` 后，保护器记录命令和资源采样。退出码 125 表示启动条件不满足，124 表示中途超限。检查日志中的 `stopped` 和子进程 `exit`，保留中断记录。计时轮需要另外按实验计划控制外部负载。

**当前处于负载保护暂停状态。** 仓库的 [guard.py](guard.py) 只提供基础保护，不检查 GPU 持续占用、CPU 忙碌率或新增换出，也不设置 MPS 分配额度。下方构建、合成和训练示例不会自动恢复[本轮附加保护](../../docs/kokoro-voices.md#暂停位置与下一步)。再次使用本机前先复核环境和运行方式。

```bash
"$P" tools/voices/guard.py --out "$R/env/example_build.jsonl" --seconds 1200 --mib 4096 \
  swift build -c release --disable-automatic-resolution -j 1 --product voice-bench-mlx
```

当前机器的 `inputs/sealed.json` 记录语料摘要。缺少开发题时，在空的结果目录下依次用 `corpus.py results/kokoro-voices/inputs`、`prompts.py` 生成开发、留出和合成参考题。后续训练还需要 `voice/v11-dev-phones` 与 `voice/v11-fit-phones`。可运行 `scan.py v11 dev v11-dev-phones` 和 `scan.py v11 fit v11-fit-phones`。这两条命令使用已构建的 `voice-bench-coreai` 做字音转换，不传 `--voices` 时无需 Core AI 权重。保留留出题的封存状态直到完成正式选声。

## 插值和原生重载

以下示例使用本轮合成对照的两个基表。先确认 `voice-bench-mlx` 与当前源码匹配。本轮使用的旧二进制拒绝 `voices_dir`。重载时改用临时目录链接原权重并展开声线表，逐行检查实际输入。当前 [native.py](native.py) 对非官方声线使用 `voices_dir`，新参数仍需重建后实测。如出现未知选项错误，先核对构建，避免误用默认声线。

```bash
"$P" tools/voices/blend.py v11 zf_008 zm_010 examplepair
"$P" tools/voices/guard.py --out "$R/env/example_mix.jsonl" --seconds 240 --mib 3072 \
  "$P" tools/voices/native.py example_mix zf_008 examplepair_128_3 examplepair_256_2 zm_010 --ids Z1,E1,Z2,E2,C1,C2
```

名字末两项代表参与混合的维度和四分位步数。步数 2 表示各占一半，`128_3` 表示前半取 75% 第二位、后半保留第一位。只在临时目录展开声线表，原始 103 张表保持不变。每个声线启动一个新进程，复用同一主权重，检查音素编号、实际取行、向量摘要、帧数和 WAV 格式。结果索引在 `quality/`，逐句音频和计时在 `bench/`。不传 `--ids` 时读完整 12 道开发题。这里跳过预热，只验证输出。

## 冻结主模型的合成对照

只使用预设生成参考音。先用 `features.py v11 zf_001 cpu example_grad` 检查正向和反向。下面是从零开始的 CPU 示例，不能续接 MPS 结果。若另做 MPS 实验，先核对[本机恢复限制](#本机检查点与恢复限制)，对照和训练两条命令都要指定 `--device mps`，另起名称。

```bash
"$P" tools/voices/guard.py --out "$R/env/example_base.jsonl" --seconds 1200 --mib 4096 \
  "$P" tools/voices/adapt.py example_base zf_099 controls
"$P" tools/voices/guard.py --out "$R/env/example_fit.jsonl" --seconds 1800 --mib 4096 \
  "$P" tools/voices/adapt.py example_fit zf_099 acoustic --controls example_base --steps 50
"$P" tools/voices/guard.py --out "$R/env/example_check.jsonl" --seconds 240 --mib 3072 \
  "$P" tools/voices/native.py example_check example_fit --ids Z1,E1
```

`acoustic` 只训练前 128 维偏移，`shared` 训练整张表共用的 256 维向量，`delta` 训练共用的 256 维偏移。三种方式都只保存一个小向量。结果在 `adapt/<名称>/`。先看 `result.json` 的 `best_step`、两种语言的距离和模型摘要。最佳步为零代表未超过初值。实际拟合时长按整句累计，单列中英两轨，未把验证语音计入录音量。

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

**当前 [adapt.py](adapt.py) 没有断点恢复参数。** 增大 `--steps` 会新开训练，`vector.npy` 也不含优化器状态。本轮在实验进程内每 10 步另存向量与 Adam 状态。常规 MPS 路径曾在第 2 步触及分配额度，随后在 `AdaINResBlock1` 使用非重入激活检查点，反向时重算。单句探针与标准前向的波形最大绝对差为零，梯度最大绝对差约 2.98×10⁻⁸。该重算方式和额外快照均未集成到 CLI。

恢复前核对权重、模型状态摘要、拟合顺序、目标、基表和训练设置。使用 `adapt/resume_fit_a128_03/progress_050.npz` 的 `step`、`vector`、`exp_avg`、`exp_avg_sq`，按种子重建前 50 步抽样顺序并与日志核对。重放第 51–60 步，与 `adapt/rfit128_150/progress_060.npz` 逐项比较，记录最大绝对差。两份文件的 SHA-256 分别以 `58bf0be53b26`、`59caec6ddf69` 开头，核验以汇总中的完整值为准。若无法重建保护、重算和恢复条件，或重放不一致，停在第 50 步，不拼接中断轮的成绩。
