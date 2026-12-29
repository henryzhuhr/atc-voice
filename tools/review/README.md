# 盲听复核工具

## 从多次 VoiceBench 运行生成复核包

从仓库根目录按[环境准备](../voices/SETUP.md)启用 review 依赖。以下示例读取两次历史运行。不加 `--asr` 只做听辨准备，**测量结束后**才能启用识别。每次选择新的输出目录，以免覆盖已填的听辨表。

```bash
uv run --extra review python tools/review/review_runs.py \
  --csv results/runs/mlx-swift-06b-vivian-formal/sentences.csv \
        results/runs/mlx-swift-06b-vivian-alternating/sentences.csv \
  --out results/three-models/quality/example --asr --kit review
```

只读显式传入的 CSV。默认保留全部非 `warmup` 行，包括冷启动、重试、失败和长跑。`--run-id`、`--phase`、`--round` 可以重复，按列取交集，轮次照抄 CSV，允许 0。六句可选 `--samples Z1,E1,Z4,E4,C1,A3`，该过滤也会截短交替轮，完整交替试听时请去掉它。

每轮每种语言从未报警样本中随机抽查一条（若有）。遇到跑道号和方向之间有插词（如 `09 or left`）、或方向重复（如 `09R right`）时追加抽查，在 `attempts.jsonl` 标记 `spot_check_reason=ambiguous_runway_side`。方向冲突和含否定词的动作仍要报警。只缓存 ASR 转写，每次复核重新比较字段并抽样。

| 产物 | 用法 |
| --- | --- |
| `listener/` | **只给听者这个目录。** 先按随机顺序听 `audio/` 和 `vhf/`，填写 `listening_sheet.csv`。再按 `sequence.csv` 分组回听，组内保持合成顺序，记录跨语种音色判断和理由 |
| `answer_key.json` | 主持人保留匿名映射、原始运行、样句、WAV 摘要及副本增益，交卷后核对 |
| `field_comparison.csv`、`attempts.jsonl` | 前者逐次列出原始转写、归一化和报警。后者另存完整 CSV 行、分段、字段对照和失败原因 |
| `human_review_queue.csv` | 复听全部报警和未筛查项。每组、每轮、每种语言有未报警样本时随机标一条 `spot_check`。有漏报时扩大到同类全部样本 |
| `summary.csv`、`summary.json` | 按运行、配置、阶段、负载、种子组及模式统计。JSON 另存输入与工具摘要、模型、参数、全批计数、空输入等异常。人工计数反映制包时的未决状态 |

`--kit all` 默认按每次可用录音生成两份副本。`--kit review` 只对 `sustained` 阶段缩减副本，保留报警、抽查和未筛查的可用音频。`--kit none` 省去听辨包。两种副本均按整句 RMS 尝试匹配至 −23 dBFS，峰值上限 0.98，保留采样率。RMS 是响度近似值。电台副本沿用 300 Hz–3 kHz 带通和轻压缩。原始 WAV 不改动。

`--asr` 与副本数量无关。脚本逐条读取成功的原始干声，用本地固定版本 Qwen3-ASR-0.6B-8bit，温度 0，只传入语种。先校验权重，离线加载，不下载。转写缓存在输出目录同级的 `asr-cache/`，按识别器、前处理文件、运行时、解码参数、语言和 WAV 的 SHA-256 区分。相同内容可复用成功转写，每条尝试独立对照答案。分段有置信信息时原样保留，缺失时不估算。字段检查覆盖呼号、前导零、跑道、频率与台站、高度、转向与航向、滑行道、风、数字和动作顺序。答案仍待审校。**报警和未报警都不能代替人工听辨。**

退出码 2 表示输入、合成、音频、转写、参考或制包有缺口，先看 `summary.json` 和逐条记录。单纯字段报警不改变退出码。运行 `uv run --extra review python -m unittest discover -s tools/review -v` 可在不加载识别模型的情况下验证流程。

## 离线盲听页

用 Python 3 标准库为已有的 `listener/` 生成 `index.html`。把示例目录换成实际的听辨目录。

```bash
uv run python tools/review/listening_page.py results/three-models/quality/example/listener
```

把完整的 `listener/` 交给听者，双击其中的 `index.html`。页面内嵌匿名编号与组序，使用相对路径播放本地 WAV，无需服务器、联网或安装依赖。浏览器需要允许本地 JavaScript、媒体播放与文件下载。默认直接使用干声和 VHF 副本。若需句尾留白，生成时加 `--listen-pad`，脚本会在 `listener/listen-pad/` 另存多 0.5 秒尾静音的试听副本。两种方式都保留原 WAV、CSV 和测量记录。

单句听写时可以切换干声与 VHF，播放位置不变。分组连听遵循 `sequence.csv` 的顺序，每组播完暂停，整组音色判断只导出到该组最后一句。导出的 `blind-listening.csv` 按单句听写表的行序排列，每个匿名编号一行。可能被电子表格识别为公式的内容会加前导单引号。

**刷新或关闭前请导出并确认保存。** 填写内容仅保存在当前页面，重新打开不会恢复记录，已有听写内容也不会嵌入生成的页面。

可用 `uv run python -B -m unittest discover -s tools/review -p test_listening_page.py -v` 验证。若本机已有 Node.js，测试还会模拟播放和 CSV 导出，无需启动浏览器。

## 复算已有盲听包

`tools/review/asr_screen.py` 读取 `results/review/blind/answer_key.json` 与对应音频，用本地 MLX ASR 转写，按 `Resources/answers.v1.json` 的草稿字段做规则化比对，输出 `results/review/asr/` 下的 JSON/CSV/README。

```bash
# 干声 24 条，主筛查（Qwen3-ASR-0.6B-8bit）
uv run --extra review python tools/review/asr_screen.py

# 可选：VHF 副本
uv run --extra review python tools/review/asr_screen.py \
  --audio-variant vhf --out-dir results/review/asr/vhf

# Whisper large-v3-turbo 独立对照（不改变主筛查计数）
uv run --extra review python tools/review/asr_screen.py \
  --model .local/mlx/models/whisper-large-v3-turbo \
  --out-dir results/review/asr/whisper_large_v3_turbo_crosscheck \
  --zh-initial-prompt '以下是简体中文的空中交通管制通话。'
```

历史干声筛查共 24 条，全部完成转写，10 条触发字段报警，14 条未报警。参考答案当时尚未冻结，VHF 副本另计。原始报告不随仓库分发。复跑后在输出目录核对 `README.md`、`field_comparison.csv` 和 `human_review_queue.csv`。保留转写时，使用 `--reuse-transcripts results/review/asr/transcripts.json` 可在不重跑 ASR 的情况下复算规则比对。

**重要边界：** 这只是计时结束后的离线 ASR 报警筛查，不能替代人工听辨。ASR 未报警 ≠ 正确；ASR 报警 ≠ TTS 错读；未做人工听辨，不得判定通过；所有样本结论一律待人工复核。模型、revision、权重 SHA-256、下载与归一化规则均记录在报告的 README 和 JSON 中。
