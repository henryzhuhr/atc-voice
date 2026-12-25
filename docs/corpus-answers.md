# 双语空管语料听写字段答案（待审校初稿）

**待审校初稿，未冻结人工结论。** 本文件是 [docs/corpus.md](corpus.md)「固定语料」20 句的听写字段答案，机读版为 [Resources/answers.v1.json](../Resources/answers.v1.json)。答案只从 [docs/corpus.md](corpus.md) 的样句原文与说明、[docs/design.md](design.md) 的读法示例推导，**没有使用任何 TTS 输出或模型结果反推正确答案**；原文或文档未确认的读法保留 `pending: true` 与说明，不把推断写成事实。

| 项 | 值 |
| --- | --- |
| 答案版本 | `answers-v1` |
| 语料版本 | `corpus-v1`；`docs/corpus.md` sha256 `7cc40d19942692c96bbd5d642cc11cc8cbd72631c9f79c73df9f9ccc942138c1` |
| 机读版 | [Resources/answers.v1.json](../Resources/answers.v1.json)（sha256 `4f674dc682ad5176edfe79007c69ac1dcfb25ce1c8da01028fba8f690ebd04b8`） |
| 语料机读版 | [Resources/corpus.v1.json](../Resources/corpus.v1.json)（sha256 `d04d6c8e7604d87cfd4f8fa5ad15604e49815ed9eb8c74387881146fc8835f97`） |
| 状态 | `draft-pending-review`；`frozen: false`；顶层 `pending: true`；条目级 pending 见各条 |
| 整理日期 | 2026-12-25 |
| 人工审校 | 未进行；**全套待审校，未冻结**。未做听辨，也不以模型输出为依据 |

## 依据与边界

- [docs/corpus.md](corpus.md) 第 5 行：「这套语料用于游戏设计，读法待审校。」
- [docs/corpus.md](corpus.md) 第 43 行：「仅供交卷后核对。斜线标记建议停顿，不输入合成器。」六句表只给「预期听清的内容」和「特别检查」，没有冻结读法。
- [docs/corpus.md](corpus.md) 第 52 行：「全表筛错前还需要补齐其余样句的字段答案，并分别确认 Z2、C3 的“三千米”、A3 的“幺两洞洞米”和 E2 高度层允许的读法。未审校字段标为待定，不用模型输出反推正确答案。」
- [docs/design.md](design.md) 第 9 行：「字幕保留 27R 和 118.1，口语按样句 C1 展开。」；第 19 行给出中文 0、1、2、7 读作「洞、幺、两、拐」和英文 `Niner`、`Decimal` 的示例。
- 航司跨语言对照只写语料内能互证的：`国航` ↔ `Air China`（Z1/E1、Z4/E4）、`东航` ↔ `China Eastern`（Z5/E5）。其余航司不补写英文/中文全名。
- 没有原始依据的航司全名、单位、读法不补写；必需但原文未写明的单位按惯例列为**候选**并标 `pending`。

**pending 语义**：顶层 `pending: true` 表示整份答案尚未冻结。条目级 `pending: true` 表示该条仍有未决读法，或该条字段答案系本次按原文补齐、未见于六句答案表；条目级 `pending: false`（Z1、E1、Z4、E4）只表示其关键内容已见六句答案表，不代表人工已冻结。

## 先看待定项

| 范围 | 待定内容 | 依据 / 说明 |
| --- | --- | --- |
| Z2、C3 | “三千米”读法 | docs/corpus.md 第52行 |
| A3 | “幺两洞洞米”读法 | docs/corpus.md 第52行 |
| E2 | 高度层 Flight Level Three One Zero 允许的读法 | docs/corpus.md 第52行 |
| Z2、Z3、Z5、E2、E3、E5、C2、C3、C4、C5、A1、A2、A4、A5 | 其余样句的字段答案（本次按原文补齐） | docs/corpus.md 第52行：“全表筛错前还需要补齐其余样句的字段答案” |
| Z5、E5、C1、C2、C3、C5 | 频率单位 | 原文与 docs/corpus.md 未写单位；MHz 仅为按航空 VHF 惯例的候选 |
| Z3、E3、C3、C4 | 航向单位 | 原文与 docs/corpus.md 未写单位；deg（度）仅为惯例候选 |
| A1、A2 | 风向单位/基准 | 原文与 docs/corpus.md 未写单位/基准；deg 仅为惯例候选 |

此外，`Z1`、`E1`、`Z4`、`E4` 虽无逐字段未决标记，仍属**待审校初稿**：六句答案表给的是预期听清内容，文档开头写明读法待审校，且尚未进行人工听辨/冻结。

## 读法约定（按语料归纳，候选，待审校）

| 项 | zh-CN | en-US |
| --- | --- | --- |
| 数字 0–9 | 0 洞、1 幺、2 两、3 三、4 四、5 五、6 六、7 拐、8 八、9 九 | 0 Zero、1 One、2 Two、3 Three、4 Four、5 Five、6 Six、7 Seven、8 Eight、9 Niner |
| 小数点 | 点 | Decimal |
| 跑道前缀 / 后缀 | 跑道 / 左、右 | Runway / Left、Right |
| 呼号与编号 | 逐位读；`09`、`090`、`017` 等保留前导 0 | 逐位读；`Zero` 保留前导 0，9 读 `Niner` |

原文明确写出的单位直接照录：`米`（m）、`feet`（ft）、`米每秒`（m/s）、`knots`（kt）。**原文与 docs/corpus.md 未写明的单位**只给候选并标 pending：频率 → `MHz`（航空 VHF 惯例）、航向 → `deg`（度）、地面风风向 → `deg`（度，基准未说明）。E2 的高度层读法按 docs 第 52 行保留 pending；`FL310` 只是候选归一化写法。

动作类型词表（由本语料原文归纳）：`takeoff_clearance` 起飞许可、`landing_clearance` 落地许可、`hold_short` 跑道外等待、`taxi_to_holding_point` 滑行至等待点（含外等待意图）、`turn` 转向、`maintain_altitude` 保持高度、`climb_and_maintain` 爬升并保持、`descend_and_maintain` 下降并保持、`go_around` 复飞、`contact` 联系。

## 总览

| 编号 | 语言 · 分组 | 字幕保留写法 | 呼号口语读法 | 动作序列（顺序） | pending | 待定字段 |
| --- | --- | --- | --- | --- | --- | --- |
| Z1 | zh-CN · short-zh | `国航 1234 / 09L / 可以起飞` | `国航幺两三四` | 1. 起飞许可 | 否 | — |
| Z2 | zh-CN · short-zh | `东航 2378 / 保持高度 3000 米` | `东航两三拐八` | 1. 保持高度 | 是 | altitude.reading |
| Z3 | zh-CN · short-zh | `南航 6600 / 右转航向 270` | `南航六六洞洞` | 1. 转向 | 是 | action[0].unit |
| Z4 | zh-CN · short-zh | `国航 017 / 09R 外等待` | `国航洞幺拐` | 1. 跑道外等待 | 否 | — |
| Z5 | zh-CN · short-zh | `东航 2378 / 联系塔台 118.1` | `东航两三拐八` | 1. 联系 | 是 | frequency.unit |
| E1 | en-US · short-en | `Air China 1234 / 09L / cleared for takeoff` | `Air China One Two Three Four` | 1. 起飞许可 | 否 | — |
| E2 | en-US · short-en | `Lufthansa 720 / climb and maintain FL310` | `Lufthansa Seven Two Zero` | 1. 爬升并保持 | 是 | altitude.reading, altitude.normalization |
| E3 | en-US · short-en | `United 859 / turn right heading 270` | `United Eight Five Niner` | 1. 转向 | 是 | action[0].unit |
| E4 | en-US · short-en | `Air China 017 / hold short of Runway 09R` | `Air China Zero One Seven` | 1. 跑道外等待 | 否 | — |
| E5 | en-US · short-en | `China Eastern 2378 / contact Tower 118.1` | `China Eastern Two Three Seven Eight` | 1. 联系 | 是 | frequency.unit |

## 逐条字段答案

### 短句（Z1–Z5、E1–E5）

#### Z1 · 国航 1234 / 09L / 可以起飞

- **原文**：`国航幺两三四，跑道洞九左，可以起飞。`　｜　**语言/分组**：zh-CN · short-zh　｜　**order**：1
- **字幕保留写法**：`国航 1234 / 09L / 可以起飞`
- **口语呼号读法**：`国航幺两三四`（字幕 `国航 1234`）
- **理解所必需的字段**：
  - 呼号：`国航 1234` / `国航幺两三四`
  - 跑道（含左右后缀）：`09L` / `跑道洞九左`
  - 起飞许可：`可以起飞` / `可以起飞`
- **字段明细**：
  - **呼号**：`国航 1234` / `国航幺两三四`（航司 `国航`；数字 `1234` → `幺两三四`，逐位读；跨语言对照：Air China（见 E1/E4））
  - **跑道**：`09L` / `跑道洞九左`（号 `09` → `洞九`；后缀 `L` = 左；前导零保留）
- **动作序列（按顺序）**：
  1. **takeoff_clearance**（起飞许可）— `可以起飞` / `可以起飞`；参数：跑道 `09L`；方向：—；单位：—；已按原文（仍待审校）
- **数字读法**：
  - 呼号数字：`1234` → `幺两三四`；逐位读；无前导零。
  - 跑道号：`09` → `洞九`；**前导零**：首位 `0` → `洞`，字幕保留 `09`；跑道号两位；首位 0 保留，读“洞”；后缀 L 读“左”。
- **前导零映射**：
  - 跑道号 `09` → `洞九`：首位 `0` → `洞`；字幕保留两位 09；首位 0 读作“洞”，不可省略或读成“九”。
- **审校状态**：
  - **六句答案表**：预期听清内容 `国航 1234 / 09L / 起飞许可`；特别检查：同一席位切换语言，左侧后缀不能丢失。
  - docs/corpus.md 六句听辨答案给出预期听清内容；全套仍为待审校初稿，未冻结人工结论。
  - **条目级 pending**：`false`（`review_status: documented_expected_content`；顶层 `frozen: false`，全套仍未冻结）

#### Z2 · 东航 2378 / 保持高度 3000 米

- **原文**：`东航两三拐八，保持高度三千米。`　｜　**语言/分组**：zh-CN · short-zh　｜　**order**：2
- **字幕保留写法**：`东航 2378 / 保持高度 3000 米`
- **口语呼号读法**：`东航两三拐八`（字幕 `东航 2378`）
- **理解所必需的字段**：
  - 呼号：`东航 2378` / `东航两三拐八`
  - 保持高度（数值+单位）：`保持高度 3000 米` / `保持高度三千米` **pending**
- **字段明细**：
  - **呼号**：`东航 2378` / `东航两三拐八`（航司 `东航`；数字 `2378` → `两三拐八`，逐位读；跨语言对照：China Eastern（见 E5））
  - **高度**：`3000 米` / `三千米`（数值 3000，单位 `m` = `米`；**pending**）
- **动作序列（按顺序）**：
  1. **maintain_altitude**（保持高度）— `保持高度 3000 米` / `保持高度三千米`；参数：高度 `3000` `m`；方向：—；单位：m；**pending**
- **数字读法**：
  - 呼号数字：`2378` → `两三拐八`；逐位读；无前导零。
  - 高度：`3000 米` → `三千米`；“三千米”读法待确认（docs/corpus.md 第52行）；数值 3000、单位 米 照原文；**pending**
- **前导零映射**：
  - 本句无前导零（数字逐位读，不省略前导位，也不补零）。
- **审校状态**：
  - **待定字段**：`altitude.reading`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - docs/corpus.md 第52行明确 Z2、C3 的“三千米”读法待确认；此处只照录原文并记数值 3000 米，不把“三千米”当作已审定读法。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

#### Z3 · 南航 6600 / 右转航向 270

- **原文**：`南航六六洞洞，右转航向两拐洞。`　｜　**语言/分组**：zh-CN · short-zh　｜　**order**：3
- **字幕保留写法**：`南航 6600 / 右转航向 270`
- **口语呼号读法**：`南航六六洞洞`（字幕 `南航 6600`）
- **理解所必需的字段**：
  - 呼号：`南航 6600` / `南航六六洞洞`
  - 转向（方向+航向）：`右转航向 270` / `右转航向两拐洞` **pending**
- **字段明细**：
  - **呼号**：`南航 6600` / `南航六六洞洞`（航司 `南航`；数字 `6600` → `六六洞洞`，逐位读；跨语言对照：语料内无对应写法（不补写））
- **动作序列（按顺序）**：
  1. **turn**（转向）— `右转航向 270` / `右转航向两拐洞`；参数：航向 `270` `deg`；方向：right；单位：deg（惯例候选，待审校）；**pending**
- **数字读法**：
  - 呼号数字：`6600` → `六六洞洞`；逐位读；两个 0 在末尾，读“洞”，不是前导零。
  - 航向：`270` → `两拐洞`；航向三位；无前导零；单位按惯例候选为度（待审校）。
- **前导零映射**：
  - 本句无前导零（数字逐位读，不省略前导位，也不补零）。
- **审校状态**：
  - **待定字段**：`action[0].unit`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - 原文与 docs/corpus.md 未写航向单位；deg（度）为惯例候选，待审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

#### Z4 · 国航 017 / 09R 外等待

- **原文**：`国航洞幺拐，跑道洞九右外等待。`　｜　**语言/分组**：zh-CN · short-zh　｜　**order**：4
- **字幕保留写法**：`国航 017 / 09R 外等待`
- **口语呼号读法**：`国航洞幺拐`（字幕 `国航 017`）
- **理解所必需的字段**：
  - 呼号（首位 0 保留）：`国航 017` / `国航洞幺拐`
  - 跑道（含左右后缀）：`09R` / `跑道洞九右`
  - 外等待意图：`外等待` / `外等待`
- **字段明细**：
  - **呼号**：`国航 017` / `国航洞幺拐`（航司 `国航`；数字 `017` → `洞幺拐`，逐位读；跨语言对照：Air China（见 E1/E4））
  - **跑道**：`09R` / `跑道洞九右`（号 `09` → `洞九`；后缀 `R` = 右；前导零保留）
- **动作序列（按顺序）**：
  1. **hold_short**（跑道外等待）— `09R 外等待` / `跑道洞九右外等待`；参数：跑道 `09R`；含外等待意图；方向：—；单位：—；已按原文（仍待审校）
- **数字读法**：
  - 呼号数字：`017` → `洞幺拐`；**前导零**：首位 `0` → `洞`，字幕保留 `017`；字幕保留三位 017；首位 0 读“洞”，不可省略。
  - 跑道号：`09` → `洞九`；**前导零**：首位 `0` → `洞`，字幕保留 `09`；跑道号两位；首位 0 保留，读“洞”；后缀 R 读“右”。
- **前导零映射**：
  - 呼号数字 `017` → `洞幺拐`：首位 `0` → `洞`；字幕保留三位 017；首位 0 读作“洞”，不可读成“幺拐”。
  - 跑道号 `09` → `洞九`：首位 `0` → `洞`；字幕保留两位 09；首位 0 读作“洞”。
- **审校状态**：
  - **六句答案表**：预期听清内容 `国航 017 / 09R 外等待`；特别检查：保留航班号首位 0，等待意图和跑道方向都要听清。
  - docs/corpus.md 六句听辨答案给出预期听清内容；全套仍为待审校初稿，未冻结人工结论。
  - **条目级 pending**：`false`（`review_status: documented_expected_content`；顶层 `frozen: false`，全套仍未冻结）

#### Z5 · 东航 2378 / 联系塔台 118.1

- **原文**：`东航两三拐八，联系塔台幺幺八点幺。`　｜　**语言/分组**：zh-CN · short-zh　｜　**order**：5
- **字幕保留写法**：`东航 2378 / 联系塔台 118.1`
- **口语呼号读法**：`东航两三拐八`（字幕 `东航 2378`）
- **理解所必需的字段**：
  - 呼号：`东航 2378` / `东航两三拐八`
  - 联系对象+频率：`联系塔台 118.1` / `联系塔台幺幺八点幺` **pending**
- **字段明细**：
  - **呼号**：`东航 2378` / `东航两三拐八`（航司 `东航`；数字 `2378` → `两三拐八`，逐位读；跨语言对照：China Eastern（见 E5））
  - **频率**：`118.1` / `幺幺八点幺`（对象 `塔台`；单位候选 `MHz`，原文未写，**pending**）
- **动作序列（按顺序）**：
  1. **contact**（联系）— `联系塔台 118.1` / `联系塔台幺幺八点幺`；参数：对象 `塔台`；频率 `118.1`；方向：—；单位：MHz（惯例候选，待审校）；**pending**
- **数字读法**：
  - 呼号数字：`2378` → `两三拐八`；逐位读；无前导零。
  - 频率：`118.1` → `幺幺八点幺`；小数点读“点”，前后逐位；单位按惯例候选为 MHz（待审校）。
- **前导零映射**：
  - 本句无前导零（数字逐位读，不省略前导位，也不补零）。
- **审校状态**：
  - **待定字段**：`frequency.unit`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - 原文与 docs/corpus.md 未写频率单位；MHz 为航空 VHF 惯例候选，待审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

#### E1 · Air China 1234 / 09L / cleared for takeoff

- **原文**：`Air China One Two Three Four, Runway Zero Niner Left, cleared for takeoff.`　｜　**语言/分组**：en-US · short-en　｜　**order**：6
- **字幕保留写法**：`Air China 1234 / 09L / cleared for takeoff`
- **口语呼号读法**：`Air China One Two Three Four`（字幕 `Air China 1234`）
- **理解所必需的字段**：
  - 呼号：`Air China 1234` / `Air China One Two Three Four`
  - 跑道（含左右后缀）：`09L` / `Runway Zero Niner Left`
  - 起飞许可：`cleared for takeoff` / `cleared for takeoff`
- **字段明细**：
  - **呼号**：`Air China 1234` / `Air China One Two Three Four`（航司 `Air China`；数字 `1234` → `One Two Three Four`，逐位读；跨语言对照：国航（见 Z1/Z4））
  - **跑道**：`09L` / `Runway Zero Niner Left`（号 `09` → `Zero Niner`；后缀 `L` = Left；前导零保留）
- **动作序列（按顺序）**：
  1. **takeoff_clearance**（起飞许可）— `cleared for takeoff` / `cleared for takeoff`；参数：跑道 `09L`；方向：—；单位：—；已按原文（仍待审校）
- **数字读法**：
  - 呼号数字：`1234` → `One Two Three Four`；逐位读；无前导零。
  - 跑道号：`09` → `Zero Niner`；**前导零**：首位 `0` → `Zero`，字幕保留 `09`；跑道号两位；首位 0 保留读 Zero；9 读 Niner；后缀 L 读 Left。
- **前导零映射**：
  - 跑道号 `09` → `Zero Niner`：首位 `0` → `Zero`；字幕保留两位 09；首位 0 读作 Zero。
- **审校状态**：
  - **六句答案表**：预期听清内容 `国航 1234 / 09L / 起飞许可`；特别检查：同一席位切换语言，左侧后缀不能丢失。
  - docs/corpus.md 六句听辨答案给出预期听清内容；全套仍为待审校初稿，未冻结人工结论。
  - **条目级 pending**：`false`（`review_status: documented_expected_content`；顶层 `frozen: false`，全套仍未冻结）

#### E2 · Lufthansa 720 / climb and maintain FL310

- **原文**：`Lufthansa Seven Two Zero, climb and maintain Flight Level Three One Zero.`　｜　**语言/分组**：en-US · short-en　｜　**order**：7
- **字幕保留写法**：`Lufthansa 720 / climb and maintain FL310`
- **口语呼号读法**：`Lufthansa Seven Two Zero`（字幕 `Lufthansa 720`）
- **理解所必需的字段**：
  - 呼号：`Lufthansa 720` / `Lufthansa Seven Two Zero`
  - 爬升并保持（高度层读法待定）：`climb and maintain FL310` / `climb and maintain Flight Level Three One Zero` **pending**
- **字段明细**：
  - **呼号**：`Lufthansa 720` / `Lufthansa Seven Two Zero`（航司 `Lufthansa`；数字 `720` → `Seven Two Zero`，逐位读；跨语言对照：语料内无对应写法（不补写））
  - **高度**：`FL310` / `Flight Level Three One Zero`（数值 310，单位 `FL` = `flight level`；**pending**）
- **动作序列（按顺序）**：
  1. **climb_and_maintain**（爬升并保持）— `climb and maintain FL310` / `climb and maintain Flight Level Three One Zero`；参数：高度 `310` `FL`；方向：—；单位：FL；**pending**
- **数字读法**：
  - 呼号数字：`720` → `Seven Two Zero`；逐位读；无前导零。
  - 高度层：`FL310` → `Flight Level Three One Zero`；高度层读法待确认（docs/corpus.md 第52行）；FL310 仅为候选归一化写法；**pending**
- **前导零映射**：
  - 本句无前导零（数字逐位读，不省略前导位，也不补零）。
- **审校状态**：
  - **待定字段**：`altitude.reading`, `altitude.normalization`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - docs/corpus.md 第52行：E2 高度层允许的读法待确认。原文为 Flight Level Three One Zero；FL310 仅为按原文归一化的候选写法，不作为已冻结读法。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

#### E3 · United 859 / turn right heading 270

- **原文**：`United Eight Five Niner, turn right heading Two Seven Zero.`　｜　**语言/分组**：en-US · short-en　｜　**order**：8
- **字幕保留写法**：`United 859 / turn right heading 270`
- **口语呼号读法**：`United Eight Five Niner`（字幕 `United 859`）
- **理解所必需的字段**：
  - 呼号：`United 859` / `United Eight Five Niner`
  - 转向（方向+航向）：`turn right heading 270` / `turn right heading Two Seven Zero` **pending**
- **字段明细**：
  - **呼号**：`United 859` / `United Eight Five Niner`（航司 `United`；数字 `859` → `Eight Five Niner`，逐位读；跨语言对照：语料内无对应写法（不补写））
- **动作序列（按顺序）**：
  1. **turn**（转向）— `turn right heading 270` / `turn right heading Two Seven Zero`；参数：航向 `270` `deg`；方向：right；单位：deg（惯例候选，待审校）；**pending**
- **数字读法**：
  - 呼号数字：`859` → `Eight Five Niner`；逐位读；9 读 Niner；无前导零。
  - 航向：`270` → `Two Seven Zero`；航向三位；无前导零；单位按惯例候选为度（待审校）。
- **前导零映射**：
  - 本句无前导零（数字逐位读，不省略前导位，也不补零）。
- **审校状态**：
  - **待定字段**：`action[0].unit`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - 原文与 docs/corpus.md 未写航向单位；deg（度）为惯例候选，待审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

#### E4 · Air China 017 / hold short of Runway 09R

- **原文**：`Air China Zero One Seven, hold short of Runway Zero Niner Right.`　｜　**语言/分组**：en-US · short-en　｜　**order**：9
- **字幕保留写法**：`Air China 017 / hold short of Runway 09R`
- **口语呼号读法**：`Air China Zero One Seven`（字幕 `Air China 017`）
- **理解所必需的字段**：
  - 呼号（首位 0 保留）：`Air China 017` / `Air China Zero One Seven`
  - 跑道（含左右后缀）：`09R` / `Runway Zero Niner Right`
  - 外等待意图：`hold short` / `hold short`
- **字段明细**：
  - **呼号**：`Air China 017` / `Air China Zero One Seven`（航司 `Air China`；数字 `017` → `Zero One Seven`，逐位读；跨语言对照：国航（见 Z1/Z4））
  - **跑道**：`09R` / `Runway Zero Niner Right`（号 `09` → `Zero Niner`；后缀 `R` = Right；前导零保留）
- **动作序列（按顺序）**：
  1. **hold_short**（跑道外等待）— `hold short of Runway 09R` / `hold short of Runway Zero Niner Right`；参数：跑道 `09R`；含外等待意图；方向：—；单位：—；已按原文（仍待审校）
- **数字读法**：
  - 呼号数字：`017` → `Zero One Seven`；**前导零**：首位 `0` → `Zero`，字幕保留 `017`；字幕保留三位 017；首位 0 读 Zero，不可省略。
  - 跑道号：`09` → `Zero Niner`；**前导零**：首位 `0` → `Zero`，字幕保留 `09`；跑道号两位；首位 0 读 Zero；9 读 Niner；后缀 R 读 Right。
- **前导零映射**：
  - 呼号数字 `017` → `Zero One Seven`：首位 `0` → `Zero`；字幕保留三位 017；首位 0 读作 Zero，不可读成 One Seven。
  - 跑道号 `09` → `Zero Niner`：首位 `0` → `Zero`；字幕保留两位 09；首位 0 读作 Zero。
- **审校状态**：
  - **六句答案表**：预期听清内容 `国航 017 / 09R 外等待`；特别检查：保留航班号首位 0，等待意图和跑道方向都要听清。
  - docs/corpus.md 六句听辨答案给出预期听清内容；全套仍为待审校初稿，未冻结人工结论。
  - **条目级 pending**：`false`（`review_status: documented_expected_content`；顶层 `frozen: false`，全套仍未冻结）

#### E5 · China Eastern 2378 / contact Tower 118.1

- **原文**：`China Eastern Two Three Seven Eight, contact Tower One One Eight Decimal One.`　｜　**语言/分组**：en-US · short-en　｜　**order**：10
- **字幕保留写法**：`China Eastern 2378 / contact Tower 118.1`
- **口语呼号读法**：`China Eastern Two Three Seven Eight`（字幕 `China Eastern 2378`）
- **理解所必需的字段**：
  - 呼号：`China Eastern 2378` / `China Eastern Two Three Seven Eight`
  - 联系对象+频率：`contact Tower 118.1` / `contact Tower One One Eight Decimal One` **pending**
- **字段明细**：
  - **呼号**：`China Eastern 2378` / `China Eastern Two Three Seven Eight`（航司 `China Eastern`；数字 `2378` → `Two Three Seven Eight`，逐位读；跨语言对照：东航（见 Z5））
  - **频率**：`118.1` / `One One Eight Decimal One`（对象 `Tower`；单位候选 `MHz`，原文未写，**pending**）
- **动作序列（按顺序）**：
  1. **contact**（联系）— `contact Tower 118.1` / `contact Tower One One Eight Decimal One`；参数：对象 `Tower`；频率 `118.1`；方向：—；单位：MHz（惯例候选，待审校）；**pending**
- **数字读法**：
  - 呼号数字：`2378` → `Two Three Seven Eight`；逐位读；无前导零。
  - 频率：`118.1` → `One One Eight Decimal One`；小数点读 Decimal，前后逐位；单位按惯例候选为 MHz（待审校）。
- **前导零映射**：
  - 本句无前导零（数字逐位读，不省略前导位，也不补零）。
- **审校状态**：
  - **待定字段**：`frequency.unit`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - 原文与 docs/corpus.md 未写频率单位；MHz 为航空 VHF 惯例候选，待审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

### 复合指令（C1–C5）

#### C1 · 国航 1234 / 滑行至 27R 外等待 / 联系塔台 118.1

- **原文**：`国航幺两三四，滑行至跑道两拐右外等待，联系塔台幺幺八点幺。`　｜　**语言/分组**：zh-CN · compound-zh　｜　**order**：11
- **字幕保留写法**：`国航 1234 / 滑行至 27R 外等待 / 联系塔台 118.1`
- **口语呼号读法**：`国航幺两三四`（字幕 `国航 1234`）
- **理解所必需的字段**：
  - 呼号：`国航 1234` / `国航幺两三四`
  - 滑行至等待点（含外等待意图）：`滑行至 27R 外等待` / `滑行至跑道两拐右外等待`
  - 联系对象+频率：`联系塔台 118.1` / `联系塔台幺幺八点幺` **pending**
- **字段明细**：
  - **呼号**：`国航 1234` / `国航幺两三四`（航司 `国航`；数字 `1234` → `幺两三四`，逐位读；跨语言对照：Air China（见 E1/E4））
  - **跑道**：`27R` / `跑道两拐右`（号 `27` → `两拐`；后缀 `R` = 右）
  - **频率**：`118.1` / `幺幺八点幺`（对象 `塔台`；单位候选 `MHz`，原文未写，**pending**）
- **动作序列（按顺序）**：
  1. **taxi_to_holding_point**（滑行至等待点（跑道外等待））— `滑行至 27R 外等待` / `滑行至跑道两拐右外等待`；参数：跑道 `27R`；含外等待意图；方向：—；单位：—；已按原文（仍待审校）
  2. **contact**（联系）— `联系塔台 118.1` / `联系塔台幺幺八点幺`；参数：对象 `塔台`；频率 `118.1`；方向：—；单位：MHz（惯例候选，待审校）；**pending**
- **数字读法**：
  - 呼号数字：`1234` → `幺两三四`；逐位读；无前导零。
  - 跑道号：`27` → `两拐`；跑道号两位；无前导零；后缀 R 读“右”。
  - 频率：`118.1` → `幺幺八点幺`；小数点读“点”，前后逐位；单位按惯例候选为 MHz（待审校）。
- **前导零映射**：
  - 本句无前导零（数字逐位读，不省略前导位，也不补零）。
- **审校状态**：
  - **六句答案表**：预期听清内容 `国航 1234 / 滑行至 27R 外等待 / 联系塔台 118.1`；特别检查：不能吞掉等待动作，频率小数点前后不得串读。
  - **待定字段**：`frequency.unit`。
  - docs/corpus.md 六句听辨答案给出预期听清内容；全套仍为待审校初稿，未冻结人工结论。
  - 原文与 docs/corpus.md 未写频率单位；MHz 为航空 VHF 惯例候选，待审校。
  - **条目级 pending**：`true`（`review_status: documented_expected_content`；顶层 `frozen: false`，全套仍未冻结）

#### C2 · Speedbird 169 / taxi to holding point 27R via Alpha Bravo / contact Tower 118.1

- **原文**：`Speedbird One Six Niner, taxi to holding point Runway Two Seven Right via Alpha Bravo, contact Tower One One Eight Decimal One.`　｜　**语言/分组**：en-US · compound-en　｜　**order**：12
- **字幕保留写法**：`Speedbird 169 / taxi to holding point 27R via Alpha Bravo / contact Tower 118.1`
- **口语呼号读法**：`Speedbird One Six Niner`（字幕 `Speedbird 169`）
- **理解所必需的字段**：
  - 呼号：`Speedbird 169` / `Speedbird One Six Niner`
  - 滑行至等待点（含滑行道与外等待意图）：`taxi to holding point 27R via Alpha Bravo` / `taxi to holding point Runway Two Seven Right via Alpha Bravo`
  - 联系对象+频率：`contact Tower 118.1` / `contact Tower One One Eight Decimal One` **pending**
- **字段明细**：
  - **呼号**：`Speedbird 169` / `Speedbird One Six Niner`（航司 `Speedbird`；数字 `169` → `One Six Niner`，逐位读；跨语言对照：语料内无对应写法（不补写））
  - **跑道**：`27R` / `Runway Two Seven Right`（号 `27` → `Two Seven`；后缀 `R` = Right）
  - **频率**：`118.1` / `One One Eight Decimal One`（对象 `Tower`；单位候选 `MHz`，原文未写，**pending**）
  - **滑行道**：`Alpha` / `Alpha`、`Bravo` / `Bravo`
- **动作序列（按顺序）**：
  1. **taxi_to_holding_point**（滑行至等待点（跑道外等待））— `taxi to holding point 27R via Alpha Bravo` / `taxi to holding point Runway Two Seven Right via Alpha Bravo`；参数：跑道 `27R`；滑行道 `Alpha`、`Bravo`；含外等待意图；方向：—；单位：—；已按原文（仍待审校）
  2. **contact**（联系）— `contact Tower 118.1` / `contact Tower One One Eight Decimal One`；参数：对象 `Tower`；频率 `118.1`；方向：—；单位：MHz（惯例候选，待审校）；**pending**
- **数字读法**：
  - 呼号数字：`169` → `One Six Niner`；逐位读；9 读 Niner；无前导零。
  - 跑道号：`27` → `Two Seven`；跑道号两位；无前导零；后缀 R 读 Right。
  - 频率：`118.1` → `One One Eight Decimal One`；小数点读 Decimal，前后逐位；单位按惯例候选为 MHz（待审校）。
- **前导零映射**：
  - 本句无前导零（数字逐位读，不省略前导位，也不补零）。
- **审校状态**：
  - **待定字段**：`frequency.unit`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - 原文与 docs/corpus.md 未写频率单位；MHz 为航空 VHF 惯例候选，待审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

#### C3 · 南航 6600 / 左转航向 090 / 保持高度 3000 米 / 联系进近 124.5

- **原文**：`南航六六洞洞，左转航向洞九洞，保持高度三千米，联系进近幺两四点五。`　｜　**语言/分组**：zh-CN · compound-zh　｜　**order**：13
- **字幕保留写法**：`南航 6600 / 左转航向 090 / 保持高度 3000 米 / 联系进近 124.5`
- **口语呼号读法**：`南航六六洞洞`（字幕 `南航 6600`）
- **理解所必需的字段**：
  - 呼号：`南航 6600` / `南航六六洞洞`
  - 转向（方向+航向）：`左转航向 090` / `左转航向洞九洞` **pending**
  - 保持高度（数值+单位）：`保持高度 3000 米` / `保持高度三千米` **pending**
  - 联系对象+频率：`联系进近 124.5` / `联系进近幺两四点五` **pending**
- **字段明细**：
  - **呼号**：`南航 6600` / `南航六六洞洞`（航司 `南航`；数字 `6600` → `六六洞洞`，逐位读；跨语言对照：语料内无对应写法（不补写））
  - **频率**：`124.5` / `幺两四点五`（对象 `进近`；单位候选 `MHz`，原文未写，**pending**）
  - **高度**：`3000 米` / `三千米`（数值 3000，单位 `m` = `米`；**pending**）
- **动作序列（按顺序）**：
  1. **turn**（转向）— `左转航向 090` / `左转航向洞九洞`；参数：航向 `090` `deg`；方向：left；单位：deg（惯例候选，待审校）；**pending**
  2. **maintain_altitude**（保持高度）— `保持高度 3000 米` / `保持高度三千米`；参数：高度 `3000` `m`；方向：—；单位：m；**pending**
  3. **contact**（联系）— `联系进近 124.5` / `联系进近幺两四点五`；参数：对象 `进近`；频率 `124.5`；方向：—；单位：MHz（惯例候选，待审校）；**pending**
- **数字读法**：
  - 呼号数字：`6600` → `六六洞洞`；逐位读；两个 0 在末尾，读“洞”，不是前导零。
  - 航向：`090` → `洞九洞`；**前导零**：首位 `0` → `洞`，字幕保留 `090`；航向三位；首位 0 保留读“洞”；单位按惯例候选为度（待审校）。
  - 高度：`3000 米` → `三千米`；“三千米”读法待确认（docs/corpus.md 第52行）；**pending**
  - 频率：`124.5` → `幺两四点五`；小数点读“点”，前后逐位；单位按惯例候选为 MHz（待审校）。
- **前导零映射**：
  - 航向 `090` → `洞九洞`：首位 `0` → `洞`；航向三位保留前导 0；首位 0 读作“洞”，读“洞九洞”。
- **审校状态**：
  - **待定字段**：`action[0].unit`, `altitude.reading`, `action[2].unit`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - 原文与 docs/corpus.md 未写航向单位；deg（度）为惯例候选，待审校。
  - docs/corpus.md 第52行明确 Z2、C3 的“三千米”读法待确认；此处只照录原文并记数值 3000 米，不把“三千米”当作已审定读法。
  - 原文与 docs/corpus.md 未写频率单位；MHz 为航空 VHF 惯例候选，待审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

#### C4 · United 859 / turn left heading 090 / descend and maintain 3000 ft

- **原文**：`United Eight Five Niner, turn left heading Zero Niner Zero, descend and maintain three thousand feet.`　｜　**语言/分组**：en-US · compound-en　｜　**order**：14
- **字幕保留写法**：`United 859 / turn left heading 090 / descend and maintain 3000 ft`
- **口语呼号读法**：`United Eight Five Niner`（字幕 `United 859`）
- **理解所必需的字段**：
  - 呼号：`United 859` / `United Eight Five Niner`
  - 转向（方向+航向）：`turn left heading 090` / `turn left heading Zero Niner Zero` **pending**
  - 下降并保持（数值+单位）：`descend and maintain 3000 ft` / `descend and maintain three thousand feet`
- **字段明细**：
  - **呼号**：`United 859` / `United Eight Five Niner`（航司 `United`；数字 `859` → `Eight Five Niner`，逐位读；跨语言对照：语料内无对应写法（不补写））
  - **高度**：`3000 ft` / `three thousand feet`（数值 3000，单位 `ft` = `feet`）
- **动作序列（按顺序）**：
  1. **turn**（转向）— `turn left heading 090` / `turn left heading Zero Niner Zero`；参数：航向 `090` `deg`；方向：left；单位：deg（惯例候选，待审校）；**pending**
  2. **descend_and_maintain**（下降并保持）— `descend and maintain 3000 ft` / `descend and maintain three thousand feet`；参数：高度 `3000` `ft`；方向：—；单位：ft；已按原文（仍待审校）
- **数字读法**：
  - 呼号数字：`859` → `Eight Five Niner`；逐位读；9 读 Niner；无前导零。
  - 航向：`090` → `Zero Niner Zero`；**前导零**：首位 `0` → `Zero`，字幕保留 `090`；航向三位；首位 0 保留读 Zero；单位按惯例候选为度（待审校）。
  - 高度：`3000 ft` → `three thousand feet`；数值 3000，单位 feet（英尺）；原文为整千读法。
- **前导零映射**：
  - 航向 `090` → `Zero Niner Zero`：首位 `0` → `Zero`；航向三位保留前导 0；首位 0 读作 Zero，读 Zero Niner Zero。
- **审校状态**：
  - **待定字段**：`action[0].unit`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - 原文与 docs/corpus.md 未写航向单位；deg（度）为惯例候选，待审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

#### C5 · Cathay 380 / hold short of Runway 27L / contact Tower 118.1

- **原文**：`Cathay Three Eight Zero, hold short of Runway Two Seven Left, contact Tower One One Eight Decimal One.`　｜　**语言/分组**：en-US · compound-en　｜　**order**：15
- **字幕保留写法**：`Cathay 380 / hold short of Runway 27L / contact Tower 118.1`
- **口语呼号读法**：`Cathay Three Eight Zero`（字幕 `Cathay 380`）
- **理解所必需的字段**：
  - 呼号：`Cathay 380` / `Cathay Three Eight Zero`
  - 外等待意图（含跑道）：`hold short of Runway 27L` / `hold short of Runway Two Seven Left`
  - 联系对象+频率：`contact Tower 118.1` / `contact Tower One One Eight Decimal One` **pending**
- **字段明细**：
  - **呼号**：`Cathay 380` / `Cathay Three Eight Zero`（航司 `Cathay`；数字 `380` → `Three Eight Zero`，逐位读；跨语言对照：语料内无对应写法（不补写））
  - **跑道**：`27L` / `Runway Two Seven Left`（号 `27` → `Two Seven`；后缀 `L` = Left）
  - **频率**：`118.1` / `One One Eight Decimal One`（对象 `Tower`；单位候选 `MHz`，原文未写，**pending**）
- **动作序列（按顺序）**：
  1. **hold_short**（跑道外等待）— `hold short of Runway 27L` / `hold short of Runway Two Seven Left`；参数：跑道 `27L`；含外等待意图；方向：—；单位：—；已按原文（仍待审校）
  2. **contact**（联系）— `contact Tower 118.1` / `contact Tower One One Eight Decimal One`；参数：对象 `Tower`；频率 `118.1`；方向：—；单位：MHz（惯例候选，待审校）；**pending**
- **数字读法**：
  - 呼号数字：`380` → `Three Eight Zero`；逐位读；无前导零。
  - 跑道号：`27` → `Two Seven`；跑道号两位；无前导零；后缀 L 读 Left。
  - 频率：`118.1` → `One One Eight Decimal One`；小数点读 Decimal，前后逐位；单位按惯例候选为 MHz（待审校）。
- **前导零映射**：
  - 本句无前导零（数字逐位读，不省略前导位，也不补零）。
- **审校状态**：
  - **待定字段**：`frequency.unit`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - 原文与 docs/corpus.md 未写频率单位；MHz 为航空 VHF 惯例候选，待审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

### 语种切换（A1–A5）

#### A1 · 海航 7321 / 09L / 可以落地 / 地面风 180 / 5 米每秒

- **原文**：`海航拐三两幺，跑道洞九左，可以落地，地面风幺八洞，五米每秒。`　｜　**语言/分组**：zh-CN · switch　｜　**order**：16
- **字幕保留写法**：`海航 7321 / 09L / 可以落地 / 地面风 180 / 5 米每秒`
- **口语呼号读法**：`海航拐三两幺`（字幕 `海航 7321`）
- **理解所必需的字段**：
  - 呼号：`海航 7321` / `海航拐三两幺`
  - 跑道（含左右后缀）：`09L` / `跑道洞九左`
  - 落地许可：`可以落地` / `可以落地`
  - 地面风（风向+风速单位）：`地面风 180 / 5 米每秒` / `地面风幺八洞，五米每秒` **pending**
- **字段明细**：
  - **呼号**：`海航 7321` / `海航拐三两幺`（航司 `海航`；数字 `7321` → `拐三两幺`，逐位读；跨语言对照：语料内无对应写法（不补写））
  - **跑道**：`09L` / `跑道洞九左`（号 `09` → `洞九`；后缀 `L` = 左；前导零保留）
  - **地面风**：`地面风 180 / 5 米每秒` / `地面风幺八洞，五米每秒`（风向 `180` → `幺八洞`，单位/基准候选 deg，**pending**；风速 `5` → `五`，单位 `m/s` = `米每秒`）
- **动作序列（按顺序）**：
  1. **landing_clearance**（落地许可）— `可以落地` / `可以落地`；参数：跑道 `09L`；方向：—；单位：—；已按原文（仍待审校）
- **数字读法**：
  - 呼号数字：`7321` → `拐三两幺`；逐位读；无前导零。
  - 跑道号：`09` → `洞九`；**前导零**：首位 `0` → `洞`，字幕保留 `09`；跑道号两位；首位 0 保留读“洞”；后缀 L 读“左”。
  - 风向：`180` → `幺八洞`；风向；单位/基准按惯例候选为度（待审校）。
  - 风速：`5 米每秒` → `五米每秒`；速度 5，单位 米每秒（原文明确）。
- **前导零映射**：
  - 跑道号 `09` → `洞九`：首位 `0` → `洞`；字幕保留两位 09；首位 0 读作“洞”。
- **审校状态**：
  - **待定字段**：`wind.direction.unit`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - 原文与 docs/corpus.md 未写风向单位/基准；deg（度）为惯例候选，待审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

#### A2 · Cathay 380 / 09L / cleared to land / wind 180 at 10 kt

- **原文**：`Cathay Three Eight Zero, Runway Zero Niner Left, cleared to land, wind One Eight Zero at One Zero knots.`　｜　**语言/分组**：en-US · switch　｜　**order**：17
- **字幕保留写法**：`Cathay 380 / 09L / cleared to land / wind 180 at 10 kt`
- **口语呼号读法**：`Cathay Three Eight Zero`（字幕 `Cathay 380`）
- **理解所必需的字段**：
  - 呼号：`Cathay 380` / `Cathay Three Eight Zero`
  - 跑道（含左右后缀）：`09L` / `Runway Zero Niner Left`
  - 落地许可：`cleared to land` / `cleared to land`
  - 地面风（风向+风速单位）：`wind 180 at 10 kt` / `wind One Eight Zero at One Zero knots` **pending**
- **字段明细**：
  - **呼号**：`Cathay 380` / `Cathay Three Eight Zero`（航司 `Cathay`；数字 `380` → `Three Eight Zero`，逐位读；跨语言对照：语料内无对应写法（不补写））
  - **跑道**：`09L` / `Runway Zero Niner Left`（号 `09` → `Zero Niner`；后缀 `L` = Left；前导零保留）
  - **地面风**：`wind 180 at 10 kt` / `wind One Eight Zero at One Zero knots`（风向 `180` → `One Eight Zero`，单位/基准候选 deg，**pending**；风速 `10` → `One Zero`，单位 `kt` = `knots`）
- **动作序列（按顺序）**：
  1. **landing_clearance**（落地许可）— `cleared to land` / `cleared to land`；参数：跑道 `09L`；方向：—；单位：—；已按原文（仍待审校）
- **数字读法**：
  - 呼号数字：`380` → `Three Eight Zero`；逐位读；无前导零。
  - 跑道号：`09` → `Zero Niner`；**前导零**：首位 `0` → `Zero`，字幕保留 `09`；跑道号两位；首位 0 读 Zero；9 读 Niner；后缀 L 读 Left。
  - 风向：`180` → `One Eight Zero`；风向；单位/基准按惯例候选为度（待审校）。
  - 风速：`10 kt` → `One Zero knots`；原文逐位读 One Zero（不是 ten）；单位 knots（节）。
- **前导零映射**：
  - 跑道号 `09` → `Zero Niner`：首位 `0` → `Zero`；字幕保留两位 09；首位 0 读作 Zero。
- **审校状态**：
  - **待定字段**：`wind.direction.unit`。
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - 原文与 docs/corpus.md 未写风向单位/基准；deg（度）为惯例候选，待审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

#### A3 · 川航 8633 / 复飞 / 爬升保持 1200 米

- **原文**：`川航八六三三，复飞，爬升保持高度幺两洞洞米。`　｜　**语言/分组**：zh-CN · switch　｜　**order**：18
- **字幕保留写法**：`川航 8633 / 复飞 / 爬升保持 1200 米`
- **口语呼号读法**：`川航八六三三`（字幕 `川航 8633`）
- **理解所必需的字段**：
  - 呼号：`川航 8633` / `川航八六三三`
  - 复飞：`复飞` / `复飞`
  - 爬升并保持（高度读法待定）：`爬升保持 1200 米` / `爬升保持高度幺两洞洞米` **pending**
- **字段明细**：
  - **呼号**：`川航 8633` / `川航八六三三`（航司 `川航`；数字 `8633` → `八六三三`，逐位读；跨语言对照：语料内无对应写法（不补写））
  - **高度**：`1200 米` / `幺两洞洞米`（数值 1200，单位 `m` = `米`；**pending**）
- **动作序列（按顺序）**：
  1. **go_around**（复飞）— `复飞` / `复飞`；参数：—；方向：—；单位：—；已按原文（仍待审校）
  2. **climb_and_maintain**（爬升并保持）— `爬升保持 1200 米` / `爬升保持高度幺两洞洞米`；参数：高度 `1200` `m`；方向：—；单位：m；**pending**
- **数字读法**：
  - 呼号数字：`8633` → `八六三三`；逐位读；无前导零。
  - 高度：`1200 米` → `幺两洞洞米`；“幺两洞洞米”读法待确认（docs/corpus.md 第52行）；1200 的两位 0 在中间，按原文读“洞洞”，不是前导零；**pending**
- **前导零映射**：
  - 本句无前导零（数字逐位读，不省略前导位，也不补零）。
- **审校状态**：
  - **六句答案表**：预期听清内容 `川航 8633 / 复飞 / 爬升保持 1200 米`；特别检查：紧急动作独立可辨，高度与单位完整。
  - **待定字段**：`altitude.reading`。
  - docs/corpus.md 六句听辨答案给出预期听清内容；全套仍为待审校初稿，未冻结人工结论。
  - docs/corpus.md 第52行明确 A3 的“幺两洞洞米”读法待确认；数值 1200 与单位 米 按原文记录，不把该口语形式当作冻结读法。
  - **条目级 pending**：`true`（`review_status: documented_expected_content`；顶层 `frozen: false`，全套仍未冻结）

#### A4 · Singapore 832 / go around / climb and maintain 4000 ft

- **原文**：`Singapore Eight Three Two, go around, climb and maintain four thousand feet.`　｜　**语言/分组**：en-US · switch　｜　**order**：19
- **字幕保留写法**：`Singapore 832 / go around / climb and maintain 4000 ft`
- **口语呼号读法**：`Singapore Eight Three Two`（字幕 `Singapore 832`）
- **理解所必需的字段**：
  - 呼号：`Singapore 832` / `Singapore Eight Three Two`
  - 复飞：`go around` / `go around`
  - 爬升并保持（数值+单位）：`climb and maintain 4000 ft` / `climb and maintain four thousand feet`
- **字段明细**：
  - **呼号**：`Singapore 832` / `Singapore Eight Three Two`（航司 `Singapore`；数字 `832` → `Eight Three Two`，逐位读；跨语言对照：语料内无对应写法（不补写））
  - **高度**：`4000 ft` / `four thousand feet`（数值 4000，单位 `ft` = `feet`）
- **动作序列（按顺序）**：
  1. **go_around**（复飞）— `go around` / `go around`；参数：—；方向：—；单位：—；已按原文（仍待审校）
  2. **climb_and_maintain**（爬升并保持）— `climb and maintain 4000 ft` / `climb and maintain four thousand feet`；参数：高度 `4000` `ft`；方向：—；单位：ft；已按原文（仍待审校）
- **数字读法**：
  - 呼号数字：`832` → `Eight Three Two`；逐位读；无前导零。
  - 高度：`4000 ft` → `four thousand feet`；数值 4000，单位 feet（英尺）；原文为整千读法。
- **前导零映射**：
  - 本句无前导零（数字逐位读，不省略前导位，也不补零）。
- **审校状态**：
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

#### A5 · 国航 1234 / 09R / 可以落地

- **原文**：`国航幺两三四，跑道洞九右，可以落地。`　｜　**语言/分组**：zh-CN · switch　｜　**order**：20
- **字幕保留写法**：`国航 1234 / 09R / 可以落地`
- **口语呼号读法**：`国航幺两三四`（字幕 `国航 1234`）
- **理解所必需的字段**：
  - 呼号：`国航 1234` / `国航幺两三四`
  - 跑道（含左右后缀）：`09R` / `跑道洞九右`
  - 落地许可：`可以落地` / `可以落地`
- **字段明细**：
  - **呼号**：`国航 1234` / `国航幺两三四`（航司 `国航`；数字 `1234` → `幺两三四`，逐位读；跨语言对照：Air China（见 E1/E4））
  - **跑道**：`09R` / `跑道洞九右`（号 `09` → `洞九`；后缀 `R` = 右；前导零保留）
- **动作序列（按顺序）**：
  1. **landing_clearance**（落地许可）— `可以落地` / `可以落地`；参数：跑道 `09R`；方向：—；单位：—；已按原文（仍待审校）
- **数字读法**：
  - 呼号数字：`1234` → `幺两三四`；逐位读；无前导零。
  - 跑道号：`09` → `洞九`；**前导零**：首位 `0` → `洞`，字幕保留 `09`；跑道号两位；首位 0 保留读“洞”；后缀 R 读“右”。
- **前导零映射**：
  - 跑道号 `09` → `洞九`：首位 `0` → `洞`；字幕保留两位 09；首位 0 读作“洞”。
- **审校状态**：
  - docs/corpus.md 第52行：全表筛错前还需要补齐其余样句的字段答案；本条字段答案按原文补齐，尚未经人工审校。
  - **条目级 pending**：`true`（`review_status: filled_from_source_pending_review`；顶层 `frozen: false`，全套仍未冻结）

## 前导零一览

以下只列字幕中保留前导 0 的数字及其口语映射；其余数字的前导零情况见各条「数字读法」。

| 编号 | 角色 | 字幕写法 | 口语读法 | 首位 0 的读法 | 说明 |
| --- | --- | --- | --- | --- | --- |
| Z1 | 跑道号 | `09` | `洞九` | `0` → `洞` | 字幕保留两位 09；首位 0 读作“洞”，不可省略或读成“九”。 |
| Z4 | 呼号数字 | `017` | `洞幺拐` | `0` → `洞` | 字幕保留三位 017；首位 0 读作“洞”，不可读成“幺拐”。 |
| Z4 | 跑道号 | `09` | `洞九` | `0` → `洞` | 字幕保留两位 09；首位 0 读作“洞”。 |
| E1 | 跑道号 | `09` | `Zero Niner` | `0` → `Zero` | 字幕保留两位 09；首位 0 读作 Zero。 |
| E4 | 呼号数字 | `017` | `Zero One Seven` | `0` → `Zero` | 字幕保留三位 017；首位 0 读作 Zero，不可读成 One Seven。 |
| E4 | 跑道号 | `09` | `Zero Niner` | `0` → `Zero` | 字幕保留两位 09；首位 0 读作 Zero。 |
| C3 | 航向 | `090` | `洞九洞` | `0` → `洞` | 航向三位保留前导 0；首位 0 读作“洞”，读“洞九洞”。 |
| C4 | 航向 | `090` | `Zero Niner Zero` | `0` → `Zero` | 航向三位保留前导 0；首位 0 读作 Zero，读 Zero Niner Zero。 |
| A1 | 跑道号 | `09` | `洞九` | `0` → `洞` | 字幕保留两位 09；首位 0 读作“洞”。 |
| A2 | 跑道号 | `09` | `Zero Niner` | `0` → `Zero` | 字幕保留两位 09；首位 0 读作 Zero。 |
| A5 | 跑道号 | `09` | `洞九` | `0` → `洞` | 字幕保留两位 09；首位 0 读作“洞”。 |

## 校验与维护

- 机读版 `Resources/answers.v1.json` 已用 JSON Schema（Draft 2020-12）校验：20 条，0 错误；并用 `jq` 复验 JSON 语法。
- 本文件与机读版逐项一致：20 条顺序/语言/分组/原文逐字等于 `Resources/corpus.v1.json`；每条字幕、口语、动作、数字、前导零映射均与机读版对应字段一致。
- 当前 `docs/corpus.md` sha256 为 `7cc40d19942692c96bbd5d642cc11cc8cbd72631c9f79c73df9f9ccc942138c1`，`Resources/corpus.v1.json` sha256 为 `d04d6c8e7604d87cfd4f8fa5ad15604e49815ed9eb8c74387881146fc8835f97`；若语料或文档变更，需重新审校答案并更新本文件（尤其是 `source_sha256` 与所有 pending 项）。
- 尚未进行：人工听辨、Z2/C3「三千米」与 A3「幺两洞洞米」读法确认、E2 高度层允许读法确认、频率/航向/风向单位确认、航司词表确认、六句答案冻结。
- 本文件未引用任何 TTS 输出、模型生成音频或听写结果；如后续进行模型预筛，听写结果只能用于预筛验收，不能反向修改本答案。
