# `tools/coreml`

Core ML / TTSKit 路线的复算与校验脚本（只读运行产物，不调用模型）。

| 脚本 | 用途 |
| --- | --- |
| `verify_manifest.py` | 校验 `voice-bench-coreml --download-only --manifest <file>` 的回执：本地文件大小 + SHA-256、manifest 摘要；`--check-hf` 时再对照 HF API 该 revision 的 LFS `sha256` / git blob SHA-1，并检查 manifest 恰好覆盖该 variant 的全部文件 |
| `summarize_screen.py` | 从 `config-*.json`、`sentences.csv`、`summary-*.json`、`startup.json` 生成逐句/启动耗时 Markdown 摘要，供人工报告引用 |

```sh
uv run python tools/coreml/verify_manifest.py \
  --manifest results/screen/coreml/model-manifest-0.6b.json --check-hf

uv run python tools/coreml/summarize_screen.py \
  results/screen/coreml/coreml-0.6b-vivian-all-prescreen --out /tmp/screen.md
```

说明：

- `results/` 被 `.gitignore` 忽略；这些脚本不写 `results/`，只在 stdout/`--out` 输出。
- `summarize_screen.py` 的“待人工听辨”固定标注不是自动听辨结论；不得据此写“预筛通过”。
- `verify_manifest.py --check-hf` 需要联网访问 `huggingface.co` 的模型 tree API；不带 `--check-hf` 完全离线。
- 后端配置键、revision、prompt cache 与 seed 语义见 `Backends/CoreML/README.md`。
