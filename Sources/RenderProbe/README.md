# RenderProbe（`render-probe`）：无窗口 Metal 代理渲染负载

`Sources/RenderProbe` 是一个纯 Swift + Metal、无窗口、无第三方依赖的**代理渲染负载**：用运行时编译的 MSL
在离屏 HDR 目标上做「compute 实例模拟 + 全屏程序化天空 + 实例化几何体」的固定场景，按 60 fps 绝对节拍渲染，
逐帧记录 GPU 执行时长与壁钟间隔，用来给 TTS 带载实验提供一个可复现的渲染竞争背景。它**不是**游戏、不是真实
游戏引擎，也不代表任何真实游戏的帧率或资源占用；所有结论只适用于本代理场景与锁定后的配置。

> 正式校准产物在 `results/render/calibration/`（`config.json`、`calibration.json`），正式空载基线在
> `results/render/baseline/`（`config.json`、`frames.csv`、`summary.json`）。`results/` 被 `.gitignore`
> 忽略，属于运行产物；本 README 与源码随分支保留。本机实测值与独占性检查见 `results/render/README.md`。

## 1. 快速使用

```bash
# 仓库根目录；只需构建 render-probe 产品（不修改 Package.swift，不新增依赖）
swift build --product render-probe
BIN=.build/debug/render-probe

# 1) 校准（正式：非 --quick；先确认没有其他重任务）
$BIN calibrate --out results/render/calibration

# 2) 正式空载基线（先预热 10 s，再按 60 fps 绝对节拍采样 60 s）
$BIN run --config results/render/calibration/config.json \
         --out results/render/baseline --warmup 10 --duration 60 --fps 60 --label baseline

# 3) 查看设备 / 系统 / 构建信息与默认参数（不渲染）
$BIN info
$BIN --help
```

正式校准前请先检查负载并留证（本仓库实测时保存到 `results/render/logs/`）：

```bash
ps -Ao pid,pcpu,pmem,etime,comm -r | head -15
```

若 `mlx` / `python` / `swift-frontend` / `clang` / `voice-bench-*` 等重任务正在跑，先用 `--quick` 做粗测，
等机器空闲后重跑正式校准和基线；`calibration.json` / `summary.json` 会记录起止 `load_average`，正式结果
说明中要写明是否独占。

`--quick` 只缩短每次 trial / 验证的时长，仍写 `config.json`（`calibration.quick = true`）和
`calibration.json`；**不要**把 quick 配置当作正式校准档位，也不要用它做正式基线。

## 2. CLI

| 子命令 | 参数 | 作用 |
| --- | --- | --- |
| `calibrate` | `--out <dir>`（必填）`[--quick]` `[--shade-iterations <n>]` | 自动调参（或手动指定 `shade_iterations` 后只做验证），写 `<out>/config.json` 与 `<out>/calibration.json` |
| `run` | `--config <path>`（必填）`--out <dir>`（必填）`[--warmup 10]` `[--duration 60]` `[--fps 60]` `[--label baseline]` `[--stop-file <path>]` | 固定配置负载：先预热后采样；写 `<out>/frames.csv`、`<out>/summary.json`，并把配置复制为 `<out>/config.json` |
| `info` | 无 | 打印设备 / 系统 / 构建 / 默认参数 / 目标的 JSON |
| `--help` / `--version` | | 用法与版本 |

- `--warmup`、`--duration` 的单位是**秒**（`--warmup 10` = 目标 fps 下约 600 帧预热；`--duration 60` = 预期 3600 个 tick）。
- `--fps` 只改变节拍目标；**校准档位只对 60 fps 定义**，用其他 fps 跑出的数值不能与 6–10 ms 档位混用。
- `run` 会校验 `scene_version` 与 `shader_source_sha256`：场景或 MSL 变了就拒绝读取旧校准（避免误用旧参数）。
  设备/registryID 与校准记录不同时只打印警告，并在 `summary.device_matches_calibration` 记 `false`。
- 正常完成（文件写出）退出码为 0；是否达标看 `calibration.json` 的 `target_met` / `memory_target_met` 和
  `summary.json` 的 `gpu_median_in_calibration_range` / `memory_target_met`。未达标时同样保留可复现配置并
  打印 `NOTE`，不伪造“达标”。

## 3. 场景构造（`render-probe-proxy-scene-v1`）

所有数值参数都在 `config.json.params`（`SceneParams`），校准只改变 `shade_iterations`（以及必要时调整
`resource_pool_textures` 以命中内存区间）；正式锁定后 `run` 不再改负载。完整公式文本也写在
`config.json.scene`，MSL 源码的 SHA-256 记录在 `scene.shader_source_sha256`。

| 部分 | 构造 |
| --- | --- |
| 渲染尺寸 / 格式 | 离屏 4096×4096（1:1，无动态分辨率），`rgba16Float` 颜色目标 + `depth32Float` 深度；无窗口、无 drawable、不依赖显示器/合成器 |
| 离屏目标环 | `resource_pool_textures` 张 4096×4096 RGBA16Float（每张 128 MiB；默认 12 张 = 1536 MiB）+ 1 张 64 MiB 深度；每帧按 `frame_index mod pool` 轮转，目标整体 clear + store，整环在预热/采样期间都会被真实渲染写入 |
| compute 循环 | `simulateInstances`：`instance_count=1024` 个线程（`instance_grid_width=32`，threadgroup 64）；每个线程用 `seed` 哈希出网格位置、高度、颜色，按 `phase` 做确定性轨道/浮动，再跑 `compute_iterations=128` 次 sin/cos 循环；输出 `CubeInstance` 缓冲区在同一 command buffer 里被几何顶点着色器读取 |
| 天空 | 全屏三角形 + 程序化片元着色器，循环 `shade_iterations` 次（旋转/收缩递推 + 倒数 + 三通道累加 + 循环后 sin 着色）；`shade_iterations` 是校准旋钮，运行时通过 uniform 传入，编译器无法展开/消除 |
| 几何 | 36 顶点立方体 × 1024 实例（每实例高度 0.55–2.9、宽度随高度变化），两盏方向光 + 边缘光；`depthCompare = less`、深度写开启；天空先画（`depthCompare = always`、不写深度），几何后画 |
| 相机循环 | `phase = 2π · ((frame_index mod 300) / 300)`（5 s @ 60 fps 一圈）；`eye = (58·cos phase, 20 + 4·sin(2·phase+0.6), 58·sin phase)`；`target = (1.5·sin(3·phase), 3.5 + 0.75·sin(2·phase+1.1), 1.5·cos(2·phase))`；`lookAt(eye, target, +Y)`，透视 `fovY=55°`、`near=0.1`、`far=500`、`aspect=1` |
| 固定种子 | `seed = 0x5EED5EED`（1592614637）；所有位置/高度/颜色/动画都只由 `frame_index`、`seed` 和参数决定，不读时间、不读随机设备 |
| 帧索引 | `frame_index` 是**已渲染帧的序号**：预热用 `-warmup_frames … -1`，采样用 `0 … frames-1`；每个采样 run 都从相机 `phase=0` 开始；掉 tick 不改变相机路径（相机按已渲染帧推进） |

渲染 API 调用是固定的：每帧 1 个 command buffer，内含（`instance_count > 0` 时）1 个 compute encoder
（一次 `dispatchThreadgroups`）和 1 个 render encoder（天空 3 顶点 draw + 几何 `drawPrimitives(instanceCount:)`），
`waitUntilCompleted()` 返回 `.completed` 后才读取 GPU 时间戳。没有动态分辨率、没有按候选调低负载。

## 4. 资源占用口径

- **主口径**：`MTLDevice.currentAllocatedSize`。它在 `MetalScene` 初始化完成（所有纹理/缓冲区/pipeline 已创建、
  预热前）读取，并由 `currentAllocatedSize` 相对创建前的增量、`recommendedMaxWorkingSetSize` 与进程
  `phys_footprint` / `resident_size` 共同说明。它是**本进程通过该 device 已分配/跟踪的 Metal 内存**，
  不是全系统 GPU 占用，不是 TTS 进程的分配，也不是「常驻内存」。
- **理论渲染资源**：`resource_pool_textures × width × height × 8`（颜色环）+ `width × height × 4`（深度）。
  默认 12 张时 = 1536 MiB + 64 MiB = 1600 MiB = 1.5625 GiB；本机 `currentAllocatedSize` 实测约 1.57 GiB
  （1 685 028 864 bytes，含 pipeline / 缓冲区等小项），`recommendedMaxWorkingSetSize = 26 800 603 136 bytes`
  （≈24.96 GiB，仅作上下文，不代表实际使用量）。
- **进程内存**：`task_info(TASK_VM_INFO)` 的 `phys_footprint` 与 `resident_size`。本机统一内存下
  `phys_footprint` 在预热/渲染后约 1.78 GB（包含已触达的 Metal 分配），而 `resident_size` 只有约 18–19 MB
  （不计 GPU 侧大分配）——所以两者分开列、**绝不与 `currentAllocatedSize` 相加**，也不拿 RSS 冒充渲染资源。
- 校准目标：`currentAllocatedSize` 落在 **[1, 2] GiB**；目标中心 1.45 GiB 仅用于决定环的张数（初始 12 张）；
  若实测越界，`calibrate` 会增/减 `resource_pool_textures` 重建场景（最多 5 次），最终张数与实测值写入
  `config.json.resource_accounting`、`calibration.json.memory` 和 `summary.memory`。
- `summary.memory` 记录：分配前、分配后、预热后、结束时、采样期观测峰值；`allocated_bytes`（顶层）=
  分配完成后的 `currentAllocatedSize`。采样期间 `currentAllocatedSize` 会因驱动/command buffer 内部缓存
  出现约 1 MiB 量级的小幅上浮（本机实测 1 685 028 864 → 1 685 749 760），`allocated_bytes_peak_observed`
  如实记录，不用它反推“泄漏”。

## 5. 计时、节拍、掉帧与统计口径

### GPU 时间

`gpu_ms = (MTLCommandBuffer.gpuEndTime − gpuStartTime) × 1000`，在 `waitUntilCompleted()` 确认 `.completed`
**之后**读取；它覆盖该 command buffer 内的 compute + 天空 + 几何。若时间戳不可用（`gpuEndTime <= 0` 或
`gpuEndTime < gpuStartTime`）或 command buffer 未完成，run 直接报错退出，不填假数。它只包含 GPU 执行段，
**不包含**排队/等待、CPU 编码/提交、以及在 tick 到来前的空闲时间；这些由 `wall_ms_since_start` /
`interval_ms` / `pacing_quality` 体现。逐帧只有这一个 GPU 区间，不平均、不挑选。

### 60 fps 真实节拍

- 采样时长为 `duration` 秒，预期 tick 数 `expected_frames = round(duration × fps)`，tick 间隔
  `tick_ms = 1000 / fps`（60 fps → 16.6667 ms）。
- 预热：`warmup_frames = round(warmup × fps)`，同样按 tick 网格渲染（相机索引 `-warmup_frames … -1`），不记录；
  预热结束后等到下一个 tick 边界，以该时刻作为采样 `t0`（第一个采样帧的 `wall_ms_since_start` 约 0）。
- 采样：第 `i` 个 tick 的截止时刻是 `t0 + i × tick`。每帧用 `mach_absolute_time` 绝对时钟定 tick；睡眠用
  `mach_wait_until(deadline − 0.35 ms)`，最后 0.35 ms 忙等（`spin_margin_ms`），以减少 CPU 竞争下的唤醒抖动；
  mach timebase 按 `mach_timebase_info` 显式换算（本机 125/3，不是 1/1）。
- 若上一帧渲染完成（GPU 完成 + 编码提交返回）时已经到达或越过下一个 tick 的截止时刻，则该 tick（以及
  中间跨过的所有 tick）**没有帧**，下一帧挂到第一个未来的 tick 上；这些 tick 计入 `dropped_frames`。
- 窗口结束于 `t0 + expected_frames × tick`；若最后一帧完成得更晚，则 `duration_s` 取实际完成时刻。
  `duration_s = (end − t0) / 1000`，`actual_fps = frames / duration_s`。

### 掉帧定义（`summary.drop_definition`）

- **主口径（掉帧/错过 tick）**：`[0, expected_frames)` 中某个计划 tick 没有帧启动，即上一帧的 GPU 工作 +
  CPU 编码提交没能在该 tick 截止前完成；`dropped_frames = expected_frames − frames = missed_ticks`。
  掉帧时 `interval_ms` 会相应变大（跳过 k 个 tick 则约为 `(k+1) × tick` 加抖动）。
- **辅助指标（长间隔）**：`long_interval_frames` 统计 `interval_ms > 1.5 × tick_ms` 的采样帧（60 fps 即
  > 25.000 ms）。`frame_index=0` 的 `interval_ms` 写 0，不参与该统计。一个帧可能启动迟到但仍落在自己的
  tick 内（不算掉帧）；`pacing_quality.start_lateness_ms` 单独量化启动相对 tick 的偏差。
- `frames_with_gpu_over_one_tick` 统计 `gpu_ms > tick_ms` 的帧（仅参考：掉帧也可能由 CPU 编码/唤醒延迟造成，
  并不等价于 `gpu_ms` 超 tick）。`first_dropped_tick_index` 和最多 64 个 `dropped_tick_indices_preview` 用于定位。

### frames.csv 列

```
frame_index,wall_ms_since_start,interval_ms,gpu_ms
```

- `frame_index`：已渲染采样帧序号，0 起连续（掉 tick 不会跳号；跨 tick 信息由 `interval_ms` / 汇总给出）。
- `wall_ms_since_start`：该帧开始（编码前）的 `mach_absolute_time` 相对采样 `t0` 的毫秒值（首帧约 0）。
- `interval_ms`：本帧与上一采样帧 `wall_ms_since_start` 之差；首帧写 0。
- `gpu_ms`：上述 command buffer 的 GPU 执行时长（毫秒）。
- 所有毫秒值写 4 位小数（µs 分辨率）；`frames.csv` 只包含采样帧，不含预热。

指定 `--stop-file` 时，探针每 30 帧检查一次文件是否出现。发现文件后，按已测节拍结束并写出完整汇总。
`requested_duration_s` 表示采样上限，`expected_frames` 仅计实际采样期内的计划帧。该模式会在原四列后追加以下字段。

- `tick_index` 是该帧对应的计划节拍序号，跳过的序号表示错过的节拍。
- `start_ticks`、`end_ticks` 是编码前与 GPU 完成等待返回后的 Mach 时钟值。`memory_ticks` 记录每帧完成后的内存采样时刻。
- `allocated_bytes`、`rss_bytes`、`footprint_bytes` 分别记录渲染进程的 Metal 分配、RSS 和物理内存占用。
- `summary.json` 的 `timestamps` 提供起止时刻和实际节拍周期，单位均为 Mach ticks。
  乘以 `system.mach_timebase_numer` 再除以 `system.mach_timebase_denom` 即可与 VoiceBench 单调时钟纳秒值对齐。

### 百分位与汇总

- `P50/P95/P99` 采用**最近秩、不插值**：对升序样本取 `sorted[ceil(p·n) − 1]`（偶数个数的 P50 取较低中位）。
  `summary.percentile_method` 记录同一口径；可用 `tools/render/recompute.py` 从 `frames.csv` 独立复算。
- `summary.gpu_ms` 给 `count/min/mean/p50/p95/p99/max`（单位 ms）；顶层另有 `gpu_ms_p50/p95/p99/max`。
- `interval_ms` 统计排除首帧（`count = frames − 1`）；`wall_span_ms = 最后帧 wall − 首帧 wall`。
- 顶层字段：`frames`、`expected_frames`、`duration_s`、`actual_fps`、`dropped_frames`、`long_interval_frames`、
  `allocated_bytes`、`params`、`device`、`system`、`build`、`timestamps` 等；完整结构见 `summary.json`。
- `pacing_quality.start_lateness_ms = wall_ms_since_start − tick_index × tick_ms`（>0 表示晚于 tick）；
  它帮助区分「GPU 变慢」与「CPU 调度/唤醒迟到」。若带载时 `interval_ms` 抖动或掉帧增加而 `gpu_ms` 不变，
  优先看这里与 `gpu_ms` 的关系，不要直接归因于 GPU。

## 6. 校准方法（`calibrate`）

目标（`config.targets`）：`gpu_ms` 中位数 ∈ **[6, 10] ms**（`gpu_ms_goal = 7.5`），`currentAllocatedSize` ∈
**[1, 2] GiB**，节拍 60 fps。校准与 `run` 使用同一套 tick 节拍与同一套 GPU 时间口径。选点取区间偏中下
（7.5 ms）是为了给 60 fps tick（16.667 ms）留出 p95 尾部与唤醒抖动的余量——中位数仍在 6–10 ms 内，
且比贴住 10 ms 更不容易在带载时因尾部帧错过 tick。

自动流程（非 `--quick`）：

1. 先按 1.45 GiB 目标与 128 MiB/张算初始颜色环张数（12），实测 `currentAllocatedSize`；越界则增减环张数重建。
2. 试 `shade_iterations = 1` 作低负载锚点；若中位数已 > 10 ms，保留 1 并标记未达标（报告限制）。
3. 从 8 起倍增，找到中位数 > 10 ms 的上界；在上下界间二分，找「中位数 ≤ 10 ms 的最大迭代数」。
4. 从该边界向下逐 1 迭代回走：直到中位数低于 6 ms、或已找到中位数 ≤ 7.5 ms 的候选并再向下测一个点、
   或达到额外 trial 上限，使 6–10 ms 区间在目标两侧都被采样；在已测 trial 中选「中位数在 [6,10] 内且最接近
   7.5 ms」的候选（没有 in-range 则选最接近区间的）。
5. 用更接近 `run` 的预热/采样长度做**验证**（默认预热 300 帧 = 5 s、采样 600 帧 = 10 s = 2 个相机循环）；
   若验证中位数出界、或验证有掉帧，则换一个候选重试（最多 4 次验证；优先少掉帧、更接近目标的候选）。
6. 最终选验证结果中「in-range 优先、无掉帧优先、掉帧少优先、最接近 7.5 ms」的一次；`target_met` 只看中位数
   是否在 [6,10]，`memory_target_met` 看 `currentAllocatedSize` 是否在 [1,2] GiB，`verification_drop_free`
   单独记录验证是否 0 掉帧。

`--quick`：trial 预热 20 帧 / 采样 60 帧，验证 60 帧 / 150 帧；用于粗测与调试，结果标记 `quick=true`。

`--shade-iterations <n>`：跳搜索，直接以该值做一次验证并写配置（`manual_shade_iterations=true`）；
用于手动调参或复核某个候选。手动值不保证达标。

`calibration.json` 记录：目标、方法、`shade_iterations`、每次 trial（阶段、迭代数、预热/采样帧数、P50/P95/P99/max、
掉帧/长间隔数）、最终验证、重试次数、内存明细、选取理由、起止时间/负载、`config_sha256`。
`config.json` 内嵌 `calibration` 摘要（`target_met`、`verification_drop_free` 等）以及全部场景参数、设备/系统/构建信息。

**注意**：CPU/GPU 被其他任务占用（编译、MLX、CoreML 等）时，GPU 时间分布和掉帧会受影响，校准可能选到偏低/偏高
的迭代数或验证有掉帧。正式校准必须等机器空闲；若验证有掉帧，先按 `ps` 结果区分「环境忙」与「候选负载过高」，
必要时重新 `calibrate`。后台系统守护进程（Spotlight、WindowServer、DSH 等）无法完全关闭，故正式基线仍需
附 `ps` 快照与 `pacing_quality` 供解读。

## 7. 产物

`calibrate --out <dir>`：

- `config.json`：`schema_version`、`scene_version`、`params`（全部场景数值）、`scene`（版本/公式/说明/MSL
  SHA-256）、`targets`、`resource_accounting`、`calibration` 摘要、`device`、`system`、`build`。
- `calibration.json`：校准过程（见上）。

`run --config ... --out <dir>`：

- `config.json`：`run` 已复制一份与输入 config 字节相同的配置（`summary.config.sha256` 为摘要）。
- `frames.csv`：逐帧采样（列见 §5）。
- `summary.json`：逐帧统计、掉帧/长间隔、节拍质量、内存、设备/系统/构建、参数、时间戳、`label`、`config` 引用等。

`summary.json` 顶层关键字段（均为 snake_case）：`label`、`scene_version`、`frames`、`expected_frames`、
`target_fps`、`requested_duration_s`、`requested_warmup_s`、`duration_s`、`actual_fps`、`wall_span_ms`、
`gpu_ms`、`gpu_ms_p50`、`gpu_ms_p95`、`gpu_ms_p99`、`gpu_ms_max`、`interval_ms`、`dropped_frames`、
`long_interval_frames`、`long_interval_threshold_ms`、`drop_definition`、`drop_detection`、`pacing_quality`、
`allocated_bytes`、`allocated_gib`、`memory_target_met`、`memory`、`gpu_timing`、`percentile_method`、
`pacing_method`、`device`、`system`、`build`、`params`、`scene`、`calibration_targets`、`calibration_quick`、
`gpu_median_in_calibration_range`、`device_matches_calibration`、`config`、`frame_csv`、`timestamps`。

`tools/render/recompute.py` 只用标准库从 `frames.csv` 独立重算 GPU 的 P50/P95/P99/max、间隔统计、长间隔数，
并核对 `summary.json` 的对应字段与 `frames + dropped_frames == expected_frames`（不依赖探针代码）。

## 8. 仅渲染基线与 TTS 带载对照

用同一发布构建和校准配置采集两组数据。以下示例用模拟语音检查时间窗口。
实际测量时，将 `--` 后的命令替换为对应的原生后端命令并核对输出目录。
MLX 和 Core ML 使用 `--load-condition render`，Core AI 在配置中设 `"loadCondition": "render"`。

```bash
swift build -c release --product render-probe
swift build -c release --product voice-bench
DIR=results/render/release
CFG="$DIR/calibration/config.json"
.build/release/render-probe calibrate --out "$DIR/calibration"
uv run python tools/render/run.py --config "$CFG" --out "$DIR/baseline"
uv run python tools/render/run.py --config "$CFG" --out "$DIR/loaded" \
  --baseline "$DIR/baseline" --sentences "$DIR/voice/sentences.csv" --timeout 7200 -- \
  .build/release/voice-bench run --out "$DIR/voice" --load-condition render --simulated --ids Z1,E1
uv run python tools/render/recompute.py "$DIR/loaded"
```

- 驱动只依赖 Python 标准库。用 `uv run python tools/render/test_run.py` 可独立验证模拟时间线和进程清理，无需 Metal。
- 每次为 `--out` 和 `--sentences` 使用新路径。基线默认预热 10 秒、采样 60 秒。带载组等首批采样帧出现后启动语音命令，
  在命令退出时通知探针收尾，持续时间无需预估。`--startup-timeout` 包含探针预热，`--timeout` 限制整条命令，
  后端单句超时仍由语音命令设置。失败保留日志和已有样本，超时退出码为 124。
- `run.json` 记录命令、时钟与退出状态。`frames.csv` 和 `summary.json` 覆盖完整渲染采样期。
  `overlap.json` 仅统计 `sentences.csv` 中除 `phase=warmup` 外各次尝试的 `[start_uptime_ns,end_uptime_ns)`。
  窗口排除加载、句间写盘和退出。失败请求如有完整时间戳也计入，另报 `failed`。省略 `--sentences` 时改用整个子进程存活期，
  标记为 `command_including_load_and_exit`，该口径仅供诊断。
- `actual_fps` 为窗口内实际启动帧数除以窗口总秒数。短窗口切分会使数值波动。掉帧按窗口内的计划节拍和对应帧号统计。
  没有计划节拍时帧率和掉帧比例留空。`gpu_ms` 只取首尾均在同一句推理内的完整帧。
  `interval_ms` 要求前后两次帧启动都在同一句内。查看分位数时同时核对各自样本量。
- `overlapping_interval_ms` 补充统计跨句首、句尾的慢帧。只要相邻两帧启动之间的时间与任一窗口有正时长重叠，
  就计入完整间隔，跨多句只计一次。该口径包含句外耗时。`overlapping_long_interval_frames` 统计其中超过 1.5 个节拍的间隔数。
  `loaded_minus_baseline` 同时列出 P50、P95、P99、样本量和长间隔数的差值。数量差受采样时长影响。
- `render_memory` 只取窗口内的内存采样点。`voice_peak_rss_mb` 取逐句上报的峰值 RSS，按 MiB 计。
  渲染与语音分开统计。不同测量时长优先比较掉帧比例，`loaded_minus_baseline` 给出带载减去基线的差值。
  代理场景的变化只反映本次竞争条件，不能据此判断真实游戏帧率或具体设备调度。

## 9. 限制与风险（必读）

1. **代理场景，不是真实游戏**：固定合成几何/天空/实例模拟，无窗口合成、无 vsync/display link、无磁盘纹理流送、
   无光追/后处理管线、无引擎级 CPU/GPU 并行；不能外推到任何真实游戏或产品的帧率/资源结论，只能说明
   「在这一个可复现的代理负载下，与 TTS 并发时的帧耗时/掉帧变化」。
2. **命令缓冲是同步等待**：每帧一个 command buffer、`waitUntilCompleted` 后才进入下一帧；CPU 编码、提交、
   GPU 执行之间没有多帧流水线，GPU 在帧间有显著空闲。它测的是「每帧 GPU 执行时间」，不是满载持续 GPU
   吞吐，也不覆盖游戏引擎的多帧 in-flight 行为。
3. **DVFS / 功耗状态影响明显**：本机实测同一 `shade_iterations` 在连续背靠背提交与 60 fps 节拍下 GPU 时长不同；
   在 60 fps 节拍下，负载超过某阈值后 GPU 时长会稳定在约 13–15 ms 的档位（本机观察）。校准是在 60 fps 节拍下
   完成的，所以 `gpu_ms` 分布依赖该节拍与负载；不要用背靠背/其他 fps/其他机器的数值套 6–10 ms 目标。
   校准时的 6–10 ms 档位与未校准时不是同一功耗状态；不同电源模式/温度/后台负载下需重跑校准并重新记录。
4. **掉帧定义包含 CPU 编码/提交延迟**：主口径是「错过 tick」，不是只看 `gpu_ms`。`frames_with_gpu_over_one_tick`
   只是参考；一个帧可能 `gpu_ms` 正常却因唤醒/CPU 抢占而迟到甚至错过 tick（看 `pacing_quality`）。
   反之 `gpu_ms` 略高也可能仍无掉帧（只要在 tick 截止前完成）。`long_interval_frames` 是辅助指标，
   不是主掉帧数；正式报告请同时写清两者。
5. **内存口径**：`MTLDevice.currentAllocatedSize` 是设备跟踪的分配总量，不是系统 GPU 使用量、不是常驻内存；
   `recommendedMaxWorkingSetSize` 是建议上限，不是占用；统一内存下 `phys_footprint` 与 `resident_size` 差异大，
   分开报告、不要相加。预热后 `currentAllocatedSize` 可能出现约 1 MiB 的驱动/command buffer 增量，属正常观察。
   探针只反映自身分配，不含并发 TTS。
6. **时间戳与节拍**：`mach_absolute_time` 在系统睡眠时停走（采样期间需保持唤醒）；本机 mach timebase 为 125/3，
   代码显式换算。忙等 0.35 ms/帧在 CPU 满载时不能消除所有唤醒延迟（`pacing_quality` 会显示剩余偏差）。
   不要把 `wall_ms_since_start` 当作 GPU 开始时间；GPU 实际起止看 `gpuStartTime/gpuEndTime`（CSV 只存差值）。
7. **校准验证长度短于正式 run**：正式验证为 5 s 预热 + 10 s 采样（2 个相机循环），正式基线为 10 s 预热 +
   60 s 采样；热/功耗漂移可能让正式基线的中位数与验证值有差异。完成正式基线后应核对
   `gpu_median_in_calibration_range`、`verification_drop_free` 和逐段漂移（`frames.csv`）；若出界或掉帧，
   先查后台负载，再考虑调整 `shade_iterations` 重校准（保留旧配置）。
8. **机器环境**：结果仅在当前主机（Apple M5 / 32 GB / macOS 27.3 / 当前 Xcode+Swift）与空闲度下有效；
   跨机、系统升级、电源/温度变化、其他 TTS/编译任务并发都不保证可复现。`--quick` 配置不能充当正式档位。
9. `run` 目前以默认 `swift build --product render-probe` 的 debug 产物为准（脚本在 GPU 等待之外执行）；
   本机正式结果是 debug 构建；如需 release 可自行 `swift build -c release --product render-probe`，但需重新
   记录构建信息并重跑校准与基线，不要混用。

## 10. 源码结构

| 文件 | 内容 |
| --- | --- |
| `main.swift` | 入口与错误退出 |
| `CLI.swift` | 参数解析、`--help`、`info` |
| `Clock.swift` | `mach_absolute_time` / `mach_wait_until` / timebase 换算 |
| `SystemInfo.swift` | 设备、系统、构建信息、进程内存快照 |
| `Models.swift` | `SceneParams`、`ProbeConfig`、`RunSummary`、统计/百分位、JSON 编解码（snake_case） |
| `MetalScene.swift` | 运行时 MSL、compute/天空/几何 pipeline、离屏目标环、相机循环、单帧提交与 GPU 时间戳 |
| `Runner.swift` | 节拍预热/采样循环、`frames.csv`、`summary.json`、掉帧与节拍质量统计、`run` |
| `Calibrator.swift` | 内存张数选择、迭代数搜索/验证、`calibration.json`、`config.json`、`calibrate` |

不修改根 `Package.swift`（已存在 `render-probe` 可执行目标）、不改其他源码/文档/结果目录；运行时编译 MSL，
不引入新依赖、不安装全局工具、不改系统设置。
