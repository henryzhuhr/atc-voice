# CPU 轻量路线预筛工具（sherpa-onnx / ONNX Runtime CPU）

本目录是 ATC Voice **轻量 CPU 路线**的六句预筛脚本，不是 Swift 正式计时 harness。

- [`prescreen.py`](prescreen.py)：调用 sherpa-onnx 官方 Python API 的离线 Kokoro TTS，生成 [`Resources/corpus.v1.json`](../../Resources/corpus.v1.json) 的 `prescreen` 六句（Z1、E1、Z4、E4、C1、A3），写原生 24 kHz 单声道 PCM16 WAV，并记录资产 SHA256、版本、声线、lexicon、线程、生成参数、逐句墙钟/音频时长/RTF/OOV 等 provenance。
- [`lexicon-supplement.txt`](lexicon-supplement.txt)：一行补充 lexicon（`niner n ˈ I n ə ɹ`）。**不是模型资产自带**；用于消除随包 lexicon 缺少 `niner` 导致的 OOV 跳过，需人工听辨确认读音。
- [`probe_repeatability.py`](probe_repeatability.py)：辅助探针，记录 Kokoro CPU 输出跨进程/连续调用的非确定性（不参与六句预筛统计）。

## 环境与安装（实际执行）

```sh
cd /Users/henryzhuhr/project/atc-voice

# 项目内 venv；不装全局依赖
UV_CACHE_DIR="$PWD/.local/cpu/uv" uv pip install --python .local/cpu/.venv/bin/python sherpa-onnx
UV_CACHE_DIR="$PWD/.local/cpu/uv" uv pip install --python .local/cpu/.venv/bin/python numpy
# 已安装：sherpa-onnx 2.0.4 / sherpa-onnx-core 2.0.4（ONNX Runtime 1.28.2）/ numpy 2.5.5；Python 3.12.13

# 模型（已下载并校验；与 .local/cpu/releases.json 的资产清单一致）
mkdir -p .local/cpu/downloads .local/cpu/models
curl -L --fail --retry 3 -o .local/cpu/downloads/kokoro-int8-multi-lang-v1_0.tar.bz2 \
  'https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-multi-lang-v1_0.tar.bz2'
shasum -a 256 .local/cpu/downloads/kokoro-int8-multi-lang-v1_0.tar.bz2
# 72c347230107ef8a31098ec4d468a605244beef5f1ed00db97efa13518800653  (132353410 bytes)
tar -xjf .local/cpu/downloads/kokoro-int8-multi-lang-v1_0.tar.bz2 -C .local/cpu/models
```

环境详情与模型文件哈希见 [`results/screen/cpu/environment.txt`](../../results/screen/cpu/environment.txt)。

## 用法

从仓库根目录运行，每个 run 对应一个 `results/screen/cpu/<run-id>/`：

```sh
# 单线程六句，stock lexicon
.local/cpu/.venv/bin/python tools/cpu/prescreen.py \
  --run-id 20261224T171758Z-kokoro-t1-stock --num-threads 1

# 四线程对照
.local/cpu/.venv/bin/python tools/cpu/prescreen.py \
  --run-id 20261224T171817Z-kokoro-t4-stock --num-threads 4

# 追加一行补充 niner 词条
.local/cpu/.venv/bin/python tools/cpu/prescreen.py \
  --run-id 20261224T171834Z-kokoro-t1-supp --num-threads 1 \
  --extra-lexicon tools/cpu/lexicon-supplement.txt
```

常用参数（`--help` 可看全部；默认值针对本次预筛）：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--run-id` | UTC 时间戳 + `-kokoro-t<N>-stock/supp` | 输出目录名（只允许字母、数字、`.`、`_`、`-`） |
| `--out-root` | `results/screen/cpu` | 输出根目录 |
| `--num-threads` | `1` | ONNX Runtime intra/inter-op 线程数 |
| `--speaker-id` | `52` | Kokoro v1.0 的 `zm_yunyang`（中文男声），六句共用 |
| `--speed` / `--silence-scale` / `--length-scale` | `1.0` / `0.2` / `1.0` | `GenerationConfig.speed`、`GenerationConfig.silence_scale`、Kokoro `length_scale` |
| `--max-num-sentences` | `1` | `OfflineTtsConfig.max_num_sentences`（按标点切分后逐句合成，停顿由 `silence_scale` 控制） |
| `--sentence-ids` | 语料 `prescreen` 列表 | 逗号分隔的语料 id；默认 Z1,E1,Z4,E4,C1,A3（按语料顺序） |
| `--extra-lexicon` | 无 | 追加到 `lexicon-us-en.txt,lexicon-zh.txt` 之后的补充 lexicon；会复制进 run 目录 |
| `--warmup-text` / `--no-warmup` | `塔台，你好。` | 六句前 1 次非语料预热（不计入六句、不用于听辨）；`--no-warmup` 关闭 |
| `--force` | 关 | 覆盖已存在的同名 run 目录 |

脚本固定使用 **`provider="cpu"`**，未暴露 GPU/Core ML 选项。`data_dir` / `lang` / `dict_dir` 不传（sherpa-onnx v2.0.4 对 Kokoro 已弃用并忽略）；语种由 lexicon 列表（`lexicon-us-en.txt` + `lexicon-zh.txt`）按文本匹配决定，没有 per-call language 参数。未启用 `rule_fsts`（六句无阿拉伯数字/日期）。

## 输出

每次 run 在 `results/screen/cpu/<run-id>/` 写出：

| 文件 | 内容 |
| --- | --- |
| `config.json` | 模型资产名/大小/SHA256/来源 URL、模型文件 SHA256、sherpa-onnx/ORT/Python/numpy 版本、host、git head、声线、lexicon 模式与 SHA256、线程、生成参数、命令、计时口径、warmup/load |
| `results.json` | 逐句完整结果（`id`、`text`、`lang`、`status`、`wall_ms`、`audio_s`、`rtf`、`samples`、`sample_rate`、`wav_path`、`wav_sha256`、`wav_bytes`、`wav_header_verified`、`peak_abs`、`rms_dbfs`、`clipped_samples`、`text_complete`、`oov_words`、`stderr_warning_lines`、`stderr_log_path`、`error`、`traceback` 等）+ `summary` + `measurement` + `errors` |
| `results.csv` | 逐句扁平表：`run_id,num_threads,speaker_id,speaker_name,lexicon_mode,id,lang,group,status,wall_ms,audio_s,rtf,samples,sample_rate,wav_path,wav_sha256,wav_bytes,peak_abs,rms_dbfs,clipped_samples,text_complete,oov_words,error` |
| `wav/<speaker>_<id>.wav` | 原生 24 kHz、单声道、16-bit PCM（模型 float32 → `clip([-1,1])` → `rint(x*32767)` → int16）；无归一化/效果 |
| `warmup/` | 预热 WAV（不计入六句、不用于听辨） |
| `logs/` | 逐句 stderr 原文（OOV 警告）、加载 stderr、`console.log`（脚本 stdout+stderr 转录） |
| `lexicon-supplement.txt` | 仅 `--extra-lexicon` 时：补充 lexicon 的 run 内副本 |
| `README.md` | 自动生成的 run 报告（配置、逐句表、OOV/同声线/限制、复跑命令） |

实际四次 run 的汇总与逐句表见 [`results/screen/cpu/README.md`](../../results/screen/cpu/README.md)。

退出码：`0` = 所有请求句均生成且 WAV 机器校验通过（可仍有 OOV → 看 `text_complete`）；`3` = 有句失败；`2` = 配置/加载等启动错误。

## 口径（务必注意）

- **Python/CPU 预筛，不是 Swift 正式计时，也不是正式成绩。** 逐句 `wall_ms` 只包住一次 `tts.generate(text, gen_config)`；`audio_s = samples/sample_rate`；`rtf = wall_s/audio_s`（越低越快）；不含模型加载/预热/写 WAV。`load_ms` 另记。每配置先预热 1 次（`塔台，你好。`）→ 六句是暖态，不是冷启动。
- **未做听辨、未做 ASR**。`text_complete=true` 只表示 sherpa-onnx 未报 OOV/unknown-token；`status=ok` 只表示生成成功且 WAV header/PCM 校验通过。生成 WAV 不是“通过”。
- **OOV**：sherpa-onnx v2.0.4 的 Kokoro 用 lexicon-only G2P；`data_dir` / `lang` 弃用忽略，OOV 词直接跳过并打印 `OOV word skipped: '<word>'`。随包 lexicon 无 `niner`，所以 stock run 的 E1/E4 文本不完整。`lexicon-supplement.txt` 补一行可消除该警告，但词条是手写的、非模型自带，必须听辨验证。
- **输出非确定性**：模型 ONNX 图内有 `RandomNormalLike` / `RandomUniformLike` 源噪声，API 无 seed；同输入跨进程/连续调用样本数与哈希均不同（见 [`results/screen/cpu/repeatability-probe.md`](../../results/screen/cpu/repeatability-probe.md)）。`wav_sha256` 仅作本次产物校验；线程对照与复跑不能假定逐位一致。
- **同声线**：固定 `sid=52`（`zm_yunyang`）用于中英六句，结构上同声线；听感上跨语种是否一致未验证。speaker 表来自官方文档 / 模型元数据（54 人）；`tts.lang` 元数据为 `en-us`，但模型是 multi-lang，语种由 lexicon 决定。

## 复现性探针（辅助）

```sh
# 每次 fresh process 运行一次；对照 results/screen/cpu/repeatability-probe.md
.local/cpu/.venv/bin/python tools/cpu/probe_repeatability.py once
.local/cpu/.venv/bin/python tools/cpu/probe_repeatability.py warm
.local/cpu/.venv/bin/python tools/cpu/probe_repeatability.py twice
.local/cpu/.venv/bin/python tools/cpu/probe_repeatability.py warm_twice
```

该探针只打印（样本数，float32 样本 SHA256 前 16 位），不写 WAV；用来验证“同输入输出不逐位一致”。不属于六句预筛本体。
