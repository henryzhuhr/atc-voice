# 盲听复核工具

## ASR 报警筛查（仅筛查，不判定）

`tools/review/asr_screen.py` 读取 `results/review/blind/answer_key.json` 与对应音频，用本地 MLX ASR 转写，按 `Resources/answers.v1.json` 的草稿字段做规则化比对，输出 `results/review/asr/` 下的 JSON/CSV/README。

```bash
# 干声 24 条，主筛查（Qwen3-ASR-0.6B-8bit）
.local/mlx/venv/bin/python tools/review/asr_screen.py

# 可选：VHF 副本
.local/mlx/venv/bin/python tools/review/asr_screen.py \
  --audio-variant vhf --out-dir results/review/asr/vhf

# Whisper large-v3-turbo 独立对照（不改变主筛查计数）
.local/mlx/venv/bin/python tools/review/asr_screen.py \
  --model .local/mlx/models/whisper-large-v3-turbo \
  --out-dir results/review/asr/whisper_large_v3_turbo_crosscheck \
  --zh-initial-prompt '以下是简体中文的空中交通管制通话。'
```

结果与完整边界说明见 [`results/review/asr/README.md`](../../results/review/asr/README.md)。`--reuse-transcripts results/review/asr/transcripts.json` 可在不重跑 ASR 的情况下复算规则比对。

**重要边界：** 这只是计时结束后的离线 ASR 报警筛查，不能替代人工听辨。ASR 未报警 ≠ 正确；ASR 报警 ≠ TTS 错读；未做人工听辨，不得判定通过；所有样本结论一律待人工复核。模型、revision、权重 SHA-256、下载与归一化规则均记录在报告的 README 和 JSON 中。
