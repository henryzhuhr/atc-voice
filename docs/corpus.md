# 双语空管语料与听辨方法

[项目首页](../README.md) · [Mac 推理实验](benchmark.md) · [游戏资产制作](product.md#话术与资产制作)

这套语料用于游戏设计，读法待审校。主持人先确认航司词表、数字变体、高度与风速单位，冻结文本和答案版本。听者先听写，再看答案。版本变化时保留旧结果与版本的对应关系。

| 用途 | 取样 | 怎样使用 |
| --- | --- | --- |
| 初选声线 | Z1、E1、Z4、E4、C1、A3 | 由同一声线生成，核对[六句答案](#六句听辨答案) |
| 原生性能 | 全表 20 句，按表序 | 短句按语言分组，复合句与切换句另列。计量见[实验验收标准](benchmark.md#指标口径与筛选目标) |
| 同席位切换 | 同一声线连续生成并试听 10 句 | A1 → A2 → A3 → A4 → A5 → E1 → Z4 → E4 → Z5 → E5。单独报告，避免重复影响主轮 |
| 游戏接入 | 同一局真实事件、真实呼号和现有拼接素材 | 按[制作与编码对照](#制作与编码对照)和[场景回放](product.md#游戏场景回放)补测 |

## 固定语料

Z、E 分别为中英文短句，C 检查多动作与停顿，A 检查语种切换。本页编号仅标识样句。航向、高度和天气等扩展题材不自动纳入首版产品。

| 编号 | 合成用文本 |
| --- | --- |
| Z1 | 国航幺两三四，跑道洞九左，可以起飞。 |
| Z2 | 东航两三拐八，保持高度三千米。 |
| Z3 | 南航六六洞洞，右转航向两拐洞。 |
| Z4 | 国航洞幺拐，跑道洞九右外等待。 |
| Z5 | 东航两三拐八，联系塔台幺幺八点幺。 |
| E1 | Air China One Two Three Four, Runway Zero Niner Left, cleared for takeoff. |
| E2 | Lufthansa Seven Two Zero, climb and maintain Flight Level Three One Zero. |
| E3 | United Eight Five Niner, turn right heading Two Seven Zero. |
| E4 | Air China Zero One Seven, hold short of Runway Zero Niner Right. |
| E5 | China Eastern Two Three Seven Eight, contact Tower One One Eight Decimal One. |
| C1 | 国航幺两三四，滑行至跑道两拐右外等待，联系塔台幺幺八点幺。 |
| C2 | Speedbird One Six Niner, taxi to holding point Runway Two Seven Right via Alpha Bravo, contact Tower One One Eight Decimal One. |
| C3 | 南航六六洞洞，左转航向洞九洞，保持高度三千米，联系进近幺两四点五。 |
| C4 | United Eight Five Niner, turn left heading Zero Niner Zero, descend and maintain three thousand feet. |
| C5 | Cathay Three Eight Zero, hold short of Runway Two Seven Left, contact Tower One One Eight Decimal One. |
| A1 | 海航拐三两幺，跑道洞九左，可以落地，地面风幺八洞，五米每秒。 |
| A2 | Cathay Three Eight Zero, Runway Zero Niner Left, cleared to land, wind One Eight Zero at One Zero knots. |
| A3 | 川航八六三三，复飞，爬升保持高度幺两洞洞米。 |
| A4 | Singapore Eight Three Two, go around, climb and maintain four thousand feet. |
| A5 | 国航幺两三四，跑道洞九右，可以落地。 |

## 六句听辨答案

仅供交卷后核对。斜线标记建议停顿，不输入合成器。

| 样句 | 预期听清的内容 | 特别检查 |
| --- | --- | --- |
| Z1、E1 | 国航 1234 / 09L / 起飞许可 | 同一席位切换语言，左侧后缀不能丢失 |
| Z4、E4 | 国航 017 / 09R 外等待 | 保留航班号首位 0，等待意图和跑道方向都要听清 |
| C1 | 国航 1234 / 滑行至 27R 外等待 / 联系塔台 118.1 | 不能吞掉等待动作，频率小数点前后不得串读 |
| A3 | 川航 8633 / 复飞 / 爬升保持 1200 米 | 紧急动作独立可辨，高度与单位完整 |

全表筛错前还需要补齐其余样句的字段答案，并分别确认 Z2、C3 的“三千米”、A3 的“幺两洞洞米”和 E2 高度层允许的读法。未审校字段标为待定，不用模型输出反推正确答案。

## 正式盲听

保留干声，另做[统一电台效果](design.md#电台效果)的试听副本。按整句匹配响度，避免逐块归一化。将模型名隐藏并随机排列，先转写关键字段，再按 1–5 分评价韵律、跨语种音色和尾音。用未见呼号单独检查泛化，不混入固定轮。听者交卷后才提供答案。

原生实验至少盲听六条核心样句和同席位交替轮，记录听者转写、实际答案、是否混淆左右、响度跳变、语速变化、口音和句尾异常。要求听者明确记录中英切换时是否仍像同一位管制员及判断理由。出现关键错误时，保留原始音频，在相同条件下重新生成并复听，区分偶发听辨分歧与可复现错误。未查清的关键错误或声线判断分歧列为待复核，不用平均音质分抵消。

## 制作与编码对照

已有合格录音可以直接做听辨、试编码与回放测试。采用实验输出时，保留原生采样率、分块记录及[选型依据](benchmark.md#可以给出哪些结论)。运行时、语料、权重和声线未变时复用原始证据。新增模型先做[预筛](benchmark.md#模型与声线预筛)，只有涉及推理的对照才需要复跑原生测量。

| 对照对象 | 做法与判据 |
| --- | --- |
| 现有拼接和同声线整句 | 比较原有槽位边界、句调、数字可辨性及触发至可听的延迟。拿不到原音时不判断相对改善 |
| 整句和呼号、动作分段 | 固定口语内容、声线和电台预设，按[正式盲听方法](#正式盲听)检查接缝与重音，尤其注意方向后缀和等待意图 |
| 无损参考和压缩副本 | 首轮可试 Opus 24 与 32 kbps。盲听核对压缩造成的误听，再比较实际文件和索引体积 |
| 新配置或发行运行时 | 从[三条路线](benchmark.md#三条推理路线)选择适用候选。内存超预算可试 4-bit 或轻量 CPU，清晰度或音色不足再考察 Qwen3-TTS 1.7B、VoxCPM2。更换运行时后核实离线能力、冷启动、包体与渲染竞争 |

若使用声纹相似度，固定提取器，用同一人和不同人的样本校准，分别报告中文内部、英文内部及中英跨语言的结果。声纹得分不能代替听者对字段和声线的判断。
