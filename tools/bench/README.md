# 在 Apple Silicon Mac 上复跑双语实验

[实验设计与判定条件](../../docs/benchmark.md) · [语料](../../docs/corpus.md) · [试听与转写](../review/README.md)

本机精简后，先看[仅用现有资源的操作](../../docs/kokoro-voices.md#只用两套本地权重)。本页保留历史对照组。恢复全部权重、转换图或运行原始候选矩阵会超出当前范围。

从仓库根目录按[环境准备](../voices/SETUP.md)完成初始化。运行器只用 Python 标准库，合成由本机 Release 版 Swift 程序完成。需要完整的本地依赖、模型、分词器和词典。缺少权重时先准备资源，计时期间不下载。当前仓库的 Swift 包还引用 `.local/coreml/argmax-oss-swift`，单独构建其他目标也要能解析该路径。

```bash
for product in voice-bench-coreai voice-bench-mlx voice-bench-coreml render-probe; do
    swift build -c release --disable-automatic-resolution --product "$product" || break
done
swift test --disable-automatic-resolution
uv run python tools/bench/test_compare.py
```

## 选择后端和输入

| 入口 | 依赖与参数 |
| --- | --- |
| `kokoro` | [Core AI 图和词典](../../docs/coreai-migration.md)。`-p compute=cpu` 选择编码偏好，`-p decoder=neuralEngine` 可另选解码偏好。`pronunciation` 可用 `original`、`atc` 或 `sandhi`。`segmentation` 可用 `whole`、`automatic` 或 `clauses`。`--stream` 仅表示按段交付 |
| `kokoro-mlx` | MLX Swift 原始整句，默认 `.local/demo-models/kokoro-82m-bf16`。与 Core AI 共用词法层，实际权重精度按文件头记录。与 `-p segmentation=whole -p trim=false` 的 Core AI 版同声线对比 |
| `mlx` | [Swift MLX 权重、流式和采样参数](../../Backends/MLX/README.md)。默认 0.6B CustomVoice 8-bit、Vivian、上游实现。`-p engine=fast` 支持独立的帧数上限系数和紧凑前缀。Base 可选上游或 Fast，必须提供独立参考 WAV 和转写 |
| `coreml` | [TTSKit 本地缓存](../../Backends/CoreML/README.md)。同一组权重分别指定 `-p compute=all`、`cpuOnly`、`cpuAndGPU` 或 `cpuAndNeuralEngine`，设备偏好由适配器传给每个组件 |
| `qwen3` | 0.6B CustomVoice 8-bit 转换的 Core AI 版，默认 `.local/coreai/qwen3-v3-mixed`。用 `talker`、`predictor`、`decoder` 分开传计算偏好。默认整句 128 帧，长图才可显式请求 192 帧。`-p trace_codes=true` 仅用于帧码诊断 |
| `cosyvoice2`、`cosyvoice3` | 参考包默认放在 `.local/three-models/refs-<代数>-<voice>`。可指定 `voice`、`refs_dir`、`steps`、`base_dir`。计算偏好可按 `llm`、`flow_enc`、`flow_est`、`hift` 拆分。`--stream` 是重算前缀的实验实现 |

同一配置用一个新编号。示例均在 `results/three-models/bench/` 下创建目录。使用已有命名的机器需改名或传 `--root`。以下是重跑举例，选型以实测记录为准。

```bash
uv run python tools/bench/compare.py kokoro example-k -p voice=zm_yunjian -p pronunciation=sandhi \
    -p encoder_path=.local/coreai/kokoro-masked/kokoro_encoder.aimodel \
    -p decoder_path=.local/coreai/kokoro-masked-decoder/kokoro_decoder.aimodel --phase formal
uv run python tools/bench/compare.py mlx example-m --stream -p engine=fast -p voice=Vivian \
    -p model_path=.local/three-models/mlx/0.6B-CustomVoice-4bit \
    -p fast_compact_prefix=true -p fast_frame_multiplier=12 \
    -p streaming_interval=0.16 -p fast_steady_frames=8 --phase formal
uv run python tools/bench/compare.py cosyvoice2 example-c -p voice=short -p steps=3 \
    -p base_dir=.local/coreai/cosyvoice2-long-p16-gf \
    -p prefill_block=16 -p sampler=top25 --phase formal
```

省略 `--phase` 运行预筛六句。`--phase cold` 只生成一次 Z1，另起三个进程用三个编号重测。其余模式默认按 Z1、E1、Z4 预热，预热失败不得选优。`--phase formal` 跑固定 20 句，`--phase alternating` 单跑交替 10 句。`--phase sustained --rounds 5` 在同一进程跑 100 句，25 轮为 500 句。变动种子加 `--seed-group variable`。`--no-warmup`、`--ids` 供诊断。

**逐项复跑选型表**可打开[候选参数](candidates.txt)。前三条例子对应 `kr`、`aq4`、`cv2`。保留要测的行，准备好相应权重和参考音后，执行 `uv run python tools/bench/batch.py tools/bench/candidates.txt`。`repeat-` 后面的名称与实测记录中 `-formal` 前的部分对应。复跑长测时改用新名称，把 `--phase formal` 替换为 `--phase sustained --rounds 25`，带载再追加 `--baseline results/three-models/render/baseline --render-config results/three-models/render/calibration/config.json`，需先生成本机基线。

批量复跑使用 `uv run python tools/bench/batch.py <参数文件>`。每行写一组 `compare.py` 的参数，使用 shell 风格引号，运行器不执行 shell。先检查重复目录，再串行启动。只要有一组生成失败或样本不齐，整批返回非零。其余组继续，机器剩余空间低于 8 GiB 时停止启动下一组。

## 复原权重与参考音

[固定版本下载工具](../mlx/fetch_variants.py)将变体保存到 `.local/three-models/mlx/`，已有同摘要的大文件可复用。模型源见每个目录的 `snapshot.json`。先按[双模型流程](../voices/README.md)准备并校验 0.6B 8-bit。仅导出这一版时跳过下方变体下载。复跑 CosyVoice 时先[准备固定源码与参考音依赖](../../docs/coreai-migration.md#准备源码与依赖)，并运行同页的 `download_cosyvoice.py`。

```bash
uv run --extra review python tools/mlx/fetch_variants.py 0.6B-CustomVoice-4bit 1.7B-CustomVoice-4bit 1.7B-CustomVoice-8bit 0.6B-Base-8bit 1.7B-Base-8bit
q=.local/coreai/qwen3-v3
qsrc=.local/mlxswift/models/mlx-community_Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit
uv run --extra coreai python tools/coreai/export_qwen3.py --model-dir "$qsrc" --out-dir "$q-mixed" --predictor-precision mixed
uv run --extra coreai python tools/coreai/export_qwen3.py --model-dir "$qsrc" --predictor-only --reuse-dir "$q-mixed" --predictor-precision mixed --fuse-predictor --out-dir "$q-mixed-fused"
uv run --extra coreai python tools/coreai/export_qwen3.py --model-dir "$qsrc" --decoder-only --reuse-dir "$q-mixed-fused" --out-dir "$q-long"
uv run --extra coreai python tools/coreai/export_qwen3.py --model-dir "$qsrc" --check-tables --out-dir "$q-long"
```

如已有同一来源的旧图，可先按导出器的 `--attention-only --reuse-dir .local/coreai` 路径重建注意力与预测器，再单独导出解码器。旧版缺失注意力权重的模型会在载入时被拒绝。FP32 预测器需独立目录并优先显式选择 `-p predictor=cpu`。全图自动调度曾在加载阶段产生很高的内存占用。

**参考音必须独立于测试句。** 真人样本取自 [Kyutai 声音捐赠集](https://huggingface.co/kyutai/tts-voices#voice-donations) 的 `voice-donations/0a67.wav`。再用前核对当前记录仍公开可用，并检查撤回请求。[捐赠条款](https://kyutai.org/legal/Terms%20of%20Use%20-%20Unmute%20Voice%20Donation%20Project%20v1.pdf)与[隐私政策](https://kyutai.org/legal/Privacy%20Policy%20-%20Unmute%20Voice%20Donation%20Project%20v1.pdf#page=5)说明捐赠、克隆与撤回流程。这里按公开捐赠流程选用，仅用于本地研究。未取得捐赠者签字原件，未做游戏发行授权审查。没有同等证据的中文真人样本留空。

源版本 `323332d33f997de8394f24a193e1a76df720e01a`，源文件 SHA-256 为 `4bd75d0ef0ad3f4e82ac075eab2a132651d2463f83bec210edeeccaf69294886`。按原生 24 kHz 单声道 PCM16 取第 72,720 至 189,360 帧，左闭右开，4.86 秒。转写为 “Good day. Good morning. Good evening.”。合成对照另用 Kokoro 的 `zm_yunxi`、`sandhi` 读“早上好，欢迎来到北京，祝大家一路平安。”，不要把这条音频当真人录音。两类参考各自预处理。

```bash
ref=.local/three-models/reference
for v in 2 3; do
    uv run --extra coreai python tools/coreai/prep_cosyvoice_refs.py --version "$v" --voice donor --wav "$ref/donor.wav" --transcript 'Good day. Good morning. Good evening.' --out-dir ".local/three-models/refs-$v-donor"
    uv run --extra coreai python tools/coreai/prep_cosyvoice_refs.py --version "$v" --voice synthetic --wav "$ref/synthetic.wav" --transcript '早上好，欢迎来到北京，祝大家一路平安。' --out-dir ".local/three-models/refs-$v-synthetic"
done
```

## 复现实验变体

从上面的虚拟环境和[原始导出](../../docs/coreai-migration.md)开始。变体放在各自独立的目录，复跑时为原有目录改用新名字，并调整下游路径。先准备好上述 `donor` 参考包再验证 HiFT。

```bash
export USE_OS_COREAI=1
uv run --extra coreai python tools/coreai/export_kokoro.py --compact-decoder
uv run --extra coreai python tools/coreai/export_kokoro.py --masked-encoder
uv run --extra coreai python tools/coreai/export_kokoro.py --masked-decoder
uv run --extra coreai python tools/coreai/export_kokoro.py --masked-decoder --decoder-precision mixed \
  --out-dir .local/coreai/kokoro-masked-decoder-mixed
uv run --extra coreai python tools/coreai/export_cosyvoice.py --version 2 --only flow \
  --causal-flow --flow-token-buckets 128 192 256 384 \
  --out-dir .local/coreai/cosyvoice2-causal --report results/three-models/exports/cosyvoice2-causal.json
uv run --extra coreai python tools/coreai/export_cosyvoice.py --version 2 --only flow \
  --flow-token-buckets 256 384 512 --hift-mel-buckets 256 512 768 1024 \
  --verification-device cpu --hift-verification-device auto \
  --hift-probe-mel .local/three-models/refs-2-donor/donor.mel.bin \
  --out-dir .local/coreai/cosyvoice2-long --report results/three-models/exports/cosyvoice2-long.json
uv run --extra coreai python tools/coreai/export_cosyvoice.py --version 3 --only flow_est --flow-est-precision ffn-fp16 \
  --verification-device cpu --out-dir .local/coreai/cosyvoice3-ffn-fp16 \
  --report results/three-models/exports/cosyvoice3-ffn-fp16.json
```

- 对照补零影响时，使用 `-p encoder_path=.local/coreai/kokoro-masked/kokoro_encoder.aimodel -p decoder_path=.local/coreai/kokoro-masked-decoder/kokoro_decoder.aimodel`。可先跑 `uv run python tools/bench/compare.py kokoro-mlx kml-test -p voice=zm_yunjian -p pronunciation=sandhi`，再用 `uv run --extra coreai python tools/coreai/kokoro_padding.py` 核对六句逐音素时长。Kokoro MLX 默认缓存上限 256 MiB，`-p cache_limit_mb=0` 保持 MLX 原有设置。
- `kr` 用修正后的两张图，默认 `padding=0`。只指定 `-p decoder_path=.local/coreai/kokoro-compact/kokoro_decoder.aimodel` 会走旧版补零图，限作诊断。用 `-p padding=8` 给图保留八帧掩码区域，实际 PCM 始终只取有效帧数乘以 600 个采样。若没有足够大的图，自动模式尝试在自然边界分句，整句限定模式报错。用 `-p speed=1.1` 在时长预测后调整每个音素帧数，记录语速和时长变化。
- CosyVoice 按上面的目录传 `-p base_dir=...`。分块因果图用 `--stream -p chunk_tokens=25` 或 50。默认固定步长。递增长度另加 `-p chunk_policy=growing`，仅限 25，其后以 50、100、100 的步长取码。分块掩码限制 Flow 看到的未来，HiFT 仍重新计算前缀。数值核对和实际语义核对分别执行。
- Qwen3 各图默认继承 `compute`。复查 FP32 时必须同时指定 `-p base_dir=.local/coreai/qwen3-v3 -p predictor=cpu`，以运行目录的 `config-*.json` 确认生效偏好。Core ML 的 `adapter_version=2` 记录 codec-0 最后一次采样和帧数，不能用新版证据补认旧运行。
- 测量所用的英文参考片段 WAV 的 SHA-256 为 `4cd2a13b8131e629ef71d4d858dde25f452cb573619e1f1fbc20b699f0dfd417`，合成对照为 `219fa2e6f3bf406f0ecb27809818653cbab01466da0924b6439ce2663e2d4da7`。文件或转写不同应单列参考组。

### 预填充、采样与投影

CosyVoice 的长输入图和混合精度图可分别加入固定长度预填充。既有目录不改写。每个新目录保留单步解码函数。先在同目录对照 `-p prefill_block=1` 与 `-p prefill_block=16`，再单独比较 `-p sampler=sort` 与 `-p sampler=top25`。32 需要重新导出匹配的入口。预填充只处理完整的块，尾部和生成阶段走单步。核对 `chunks/*.metrics.json` 中的语音码、停止码、调用数和耗时。采样耗时已经包含在逐步生成时间内。

```bash
export USE_OS_COREAI=1
uv run --extra coreai python tools/coreai/export_cosyvoice.py --version 2 --only llm --prefill-block 16 \
    --base-dir .local/coreai/cosyvoice2-long --out-dir .local/coreai/cosyvoice2-long-p16
uv run --extra coreai python tools/coreai/export_cosyvoice.py --version 3 --only llm --prefill-block 16 \
    --base-dir .local/coreai/cosyvoice3-ffn-fp16 --out-dir .local/coreai/cosyvoice3-ffn-fp16-p16
```

Qwen3-TTS 的 MLX Fast 版本支持 `-p fast_capture_weights=both` 和 `-p fast_fuse_projections=both`，两个选项独立，可取 `none`、`cp`、`talker` 或 `both`。先用 `-p trace_codes=true` 检查匹配的精度、权重、前缀和种子下语音码与 EOS，再关闭逐码记录计时。详见 [Fast 实验开关](../../Backends/MLX/README.md)。

CosyVoice 还可在相同的预填充导出命令上分别追加 `--grouped-attention`、`--fuse-projections` 或同时使用。前者按键值头分组计算，后者在量化前沿输出维合并投影。各变体使用新的 `--out-dir`。查阅其中 `llm-export.json` 的单步、分块输出和 KV 对照。在宿主再次核对语音码、停止码和波形。长版 3 使用如下生成命令，再以生成目录为 `--base-dir` 导出 LLM。

```bash
uv run --extra coreai python tools/coreai/export_cosyvoice.py --version 3 --only flow --flow-est-precision ffn-fp16 \
    --flow-token-buckets 256 384 512 --hift-mel-buckets 256 512 768 1024 \
    --verification-device cpu --hift-verification-device auto \
    --hift-probe-mel .local/three-models/refs-3-donor/donor.mel.bin \
    --out-dir .local/coreai/cosyvoice3-long --report results/three-models/exports/cosyvoice3-long.json
```

**生成选型表的三张语言模型图。** 先按前文准备两代 `long` 目录。2 的分块对照另需下方的因果长图。若只复跑整句，跳过因果图和循环中的 `2-causal-long`。预填充和自回归共用一份模型。

```bash
uv run --extra coreai python tools/coreai/export_cosyvoice.py --version 2 --only flow --causal-flow \
    --flow-token-buckets 128 256 384 512 --hift-mel-buckets 256 512 768 1024 \
    --verification-device cpu --hift-verification-device auto \
    --hift-probe-mel .local/three-models/refs-2-donor/donor.mel.bin \
    --out-dir .local/coreai/cosyvoice2-causal-long \
    --report results/three-models/exports/cosyvoice2-causal-long.json
for variant in 2-long 3-long 2-causal-long; do
    base=".local/coreai/cosyvoice$variant"
    uv run --extra coreai python tools/coreai/export_cosyvoice.py --version "${variant%%-*}" --only llm \
        --base-dir "$base" --out-dir "$base-p16-gf" --prefill-block 16 \
        --grouped-attention --fuse-projections
done
```

早期短桶诊断 `cc-short-grow` 的底图用 `cosyvoice2-causal`，导出同样的分组与合并选项，再将选型表的 `ccl` 目录改为 `cosyvoice2-causal-p16-gf` 并去掉 `--phase formal`。诊断注意力溢出时，独立导出 LLM 并加入 `--attention-precision prescale` 或 `fp32`，各自另选空目录。强制 `llm=neuralEngine` 曾产生非有限结果，务必检查错误和原文。

### 将参考音停顿与指令变化分开

确认上述授权与摘要后，用 `uv run python tools/bench/prepare_reference.py "$ref/voice-donations/0a67.wav" "$ref/donor.wav"` 恢复 4.86 秒对照。另存为 `"$ref/short.wav"` 并加 `--short` 可生成 3.06 秒的停顿对照。语音内容、转写及语速保持，去掉部分静音，在两个静音交界各交叠 10 ms。CosyVoice 的 `--voice` 和输出目录末尾均改为 `short`，Qwen3-TTS Base 只更换 `ref_audio`。这些变化会影响模型采样，不作为同码加速实验。

独立测量参考音准备成本时，每次用新进程、一个输入和一个新输出目录，在 `prep_cosyvoice_refs.py` 后追加 `--stats`。记录不含模块导入的 ONNX 会话准备、音频特征提取及写盘耗时，macOS 另报进程 RSS 高水位和相对创建会话前的高水位增量。不要将高水位增量视为常驻内存。MLX Base 的对应记录在 `config-*.json` 的 `reference_preparation_ms` 与 `reference_mlx_active_bytes_delta`，两组统计边界不同。

```bash
out=results/three-models
uv run python tools/bench/holdout.py "$out/changed-callsigns"
uv run python tools/bench/holdout.py --fields "$out/changed-fields"
```

对两组分别在预筛命令后加 `--no-warmup --corpus <目录>/corpus.json`，沿用固定的六个样句编号。转写还须传同目录的 `--answers <目录>/answers.json` 与 `--corpus`。第一组只替换航班号并保留位宽和前导零。第二组保留原呼号，分别更换起降许可、跑道左右、频率和高度。两个目录的答案均未人工审校，不能与固定轮或彼此混合计分。

## 计时、资源与证据

默认模型初始化预算 120 秒，从启动子进程到出现配置快照。单句预算 90 秒。若原生调用不响应取消，监督程序在超过单句预算 5 秒仍无新的 CSV 行时终止本次进程。监督程序每约 250 毫秒采一次基准子进程的 RSS 和物理内存记账值，任一超过 8192 MiB 时停止。两条保护线分别由 `--max-rss-mib` 和 `--max-footprint-mib` 指定。物理记账值读取失败时保留空值和采样次数，不能推断未超限。引入第二条保护前的旧记录只检查 RSS。这个保护上限与[性能初筛门槛](../../docs/benchmark.md#指标口径与筛选目标)独立。超时、异常退出、预热失败或未完整交付都保留，不用下一次重测覆盖。`watch.json` 仅记录监督程序观察值。逐句 RSS 峰值只在生成期间每 50 毫秒及分块回调采样，未捕获的瞬时峰值可能更高。释放输出 PCM 后记录 RSS、物理内存占用和系统温度等级。

- `run.json` 和 `config-*.json` 分别记录请求和实际配置，`process.json` 给出命令、成功数、预热、行数与进程退出信息。计时用单调时钟。冷启动取进程启动到第一句完整结束，不含进程退出与写盘。
- `sentences.csv` 中 `streaming` 表示请求模式，`delivery_mode` 标明实际路径。按段、前缀重算和模型原生流式单列。单块不能验证连续播放。汇总的 `native_speech_confirmed_p95_ms` 按存档 PCM 重算连续三个有效窗均可见的时刻。若只有部分原生多块样句能模拟播放，`native_underruns` 留空，另列已核验子集和缺失原因。合成成功仍需检查 `underruns`、`buffer_ready_ms`、首个含语音块和关键字段。
- 用 [RenderProbe](../../Sources/RenderProbe/README.md) 校准 Release 场景，另采基线。带载时同时传 `--baseline <基线目录> --render-config <校准配置>`。`render/overlap.json` 只统计与非预热生成相交的帧。
- 用 `uv run python tools/bench/summarize.py <一组或多组运行目录> --out <汇总.json>` 按逐句 WAV、分块与轮次汇总交叉复算，同时输出 CSV。统计从所有成功行重新计算，报告列出缺失和失败。仅在两种语言都完整时比较较慢的一侧。
- 计时结束后另做[转写与听辨](../review/README.md)。Core ML 的设备计划用 `swift tools/coreml/compute_plan.swift <运行目录>/startup.json` 检查。计划、运行时偏好和实际硬件活动是三项不同证据。


### 单独采集 ANE 证据

从一个成功的运行目录拷贝 `run.json` 到新的跟踪目录，给 `runID`、`outputDir` 换新值，`sampleIDs` 设为 Z1 和 E1，所有资源路径改为绝对路径。保留后端参数。下面以准备好的 Core ML 配置为例。Core AI 切换模板为 `Core AI`，可执行文件改用 `voice-bench-coreai`，额外导出 `CoreAIProfile`。导出前用 `--toc` 核对本机表名。

```bash
d="$PWD/results/three-models/traces/my-trial"
HF_HUB_OFFLINE=1 xcrun xctrace record --template 'Core ML' --output "$d/run.trace" \
  --time-limit 80s --target-stdout "$d/stdout.log" --launch -- \
  "$PWD/.build/release/voice-bench-coreml" --config "$d/config.json" --rounds 1
xcrun xctrace export --input "$d/run.trace" --toc > "$d/toc.xml"
for schema in ane-hw-intervals time-profile; do
    xcrun xctrace export --input "$d/run.trace" \
      --xpath "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"$schema\"]" > "$d/$schema.xml"
done
uv run python tools/bench/trace_summary.py "$d"
```

`time-profile` 按进程筛选，统计直接求值调用栈的采样点。相同调用可能覆盖多个采样点，耗时短的调用也可能完全未被采样。设备事件、编译与载入不能替代进程归因。原始跟踪可能包含其他系统活动，留在本机。

### 采集独立功耗轮

用本机已有的 [macmon](https://github.com/vladkens/macmon#power-sources-and-macos-27) 和 `tools/bench/power.py`。复现实验使用 [0.13.0 的 arm64 发布包](https://github.com/vladkens/macmon/releases/expanded_assets/v0.13.0)，压缩包 SHA-256 为 `e63335d335973f3651f8aeea5192a97dcc1199bbb035f0d87b5173badebdf44d`。下例中 `--` 后为一整行 `compare.py` 参数。程序只启动 `pipe` 读取总量，输出保留六项功耗通道。计时阶段不打开功耗采样。

```bash
uv run python tools/bench/power.py --macmon .local/three-models/power/macmon -- \
    coreml watts-example --stream -p compute=cpuAndNeuralEngine
```

前后各记录 8 秒无本次基准进程的背景值，进程结束后先间隔 1 秒。用连续两次采样接收时间近似计数窗口，按重叠时长加权。从首条正式请求开始至最后一条结束，包括句间写盘空隙，排除加载、预热与尾部退出。未覆盖完整窗口或通道缺测不补零。每秒音频的芯片能耗用芯片平均功率乘以窗口时长，再除以各句总音频时长。该值包括后台活动和音频静音，不代表模型独占功耗。失败轮保留原始样本，不能参与能耗排序。


### 只重放语音解码器

目标是把停止条件、语速与拓词差异隔离开。必须先生成完整的语音码记录和一份真实 Core ML 启动快照。下面固定输入和每组独立输出，两个采样模式分别每次消费 1 和 4 帧。每个样本取已观察到 EOS 的完整记录的前 60 帧，不向尾部补零。仅比较等长计算量，不能用截取的 PCM 判断整句语义。缓存构造与写盘不进入解码耗时。

```bash
uv run python tools/bench/compare.py mlx replay-input -p engine=fast -p voice=Vivian \
  -p fast_compact_prefix=true -p fast_frame_multiplier=8 --stream -p streaming_interval=0.24 \
  -p trace_codes=true --ids Z1,E1 --no-warmup
uv run python tools/bench/compare.py coreml replay-setup --stream -p compute=all
b=results/three-models/bench
for mode in latency throughput; do
  for units in cpuOnly cpuAndNeuralEngine cpuAndGPU all; do
    .build/release/voice-bench-coreml replay-decoder --startup "$b/replay-setup/startup.json" \
      --compute "$units" --mode "$mode" --rounds 12 --out "$b/../replay-repeat/$mode-$units" \
      "$b/replay-input/chunks/Z1-r0-a1.metrics.json" "$b/replay-input/chunks/E1-r0-a1.metrics.json"
  done
done
```

输出的 `replay.json` 包含各轮的 `codesSHA256`、第一块可读时间、总时间、样本数量及起止时间。跨组先核对相同样句的码摘要、样本数量和采样率，另检查每条首轮的 `.f32le` 单声道文件。单独采功耗时用 `tools/bench/power.py` 的 `capture` 包围各进程，按首个样本的 `startUptimeNs` 到最后一个样本的 `endUptimeNs` 截取。组件单独运行和全流程中的计算资源竞争不同。
