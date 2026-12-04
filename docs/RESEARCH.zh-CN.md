![Passenger Experience Reliability](reports/figures/research_header.svg)

# 乘客体验可靠性分析

[![CI](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10–3.14-356C8C)](pyproject.toml)
[![MIT](https://img.shields.io/badge/Code-MIT-00877e)](LICENSE)

**检查缺题问卷、比较稳健模型，算清自动判断与人工复核的代价。**

这是一个本地研究工具箱：提供 CSV 输入检查、CatBoost/TabM 对照实验、离线交互报告、官方年度调查测试和合成数据生成。
帮助回答三个问题：**缺了什么、哪些方法改善了预测质量、一个决策策略会带来多少复核工作？**

[English](RESEARCH.md) · 这是保留的研究线；当前产品见 [ReviewFlow](REVIEWFLOW.zh-CN.md) · [功能详解](docs/FEATURES.md) · [文档导航](docs/INDEX.md) · [研究故事](docs/RESEARCH_STORY.zh-CN.md)

> 不是已经部署的旅客风险服务。输入检查器不加载模型；实验会重新拟合各自模型，仓库不附带预训练研究模型。
> 总评已经存在时直接读取，不能用模型估计替代真实回答。

## 项目能做什么

| 功能 | 输入 → 输出 | 使用方式与前提 |
|---|---|---|
| **批量检查问卷输入** | CSV → 每行处理建议、缺失评分数量/名称、非法范围原因 | `inspect-quality`；安装后即可用，无需真实数据或 GPU |
| **比较模型与缺题处理** | 源问卷＋固定配置 → CatBoost/TabM 训练、完整/缺题指标、校准和预测集合诊断 | `study` 后执行 `report`；需要源数据与 `.[research]` |
| **直观看自动处理的代价** | 已完成聚合结果 → 实际接受率、每千条错误/复核量、假设成本 | 下载 HTML 用浏览器打开，无需安装、上传或服务端 |
| **做官方跨年验证** | SFO 2016 训练/校准＋2017 测试 → 独立机场评级指标、加权诊断和类别覆盖 | `fetch-sfo` → `sfo-study` → `sfo-report` |
| **生成机制可控的压力数据** | 种子＋明确机制 → 虚构 CSV 和生成参数/来源清单 | `synthetic-suite`；支持 MCAR/MAR/MNAR 与机制变化，不使用真实源数据 |

检查器只检查 **14 项服务评分与已存在的总评**，不是全部字段的生产校验器。
“可进入研究评分”仅表示输入规则通过，不等于已经预测、可靠性认证或分布外检测。[完整输入输出与命令](docs/FEATURES.md)

## 一张问卷进去，得到什么结果

![手写虚构问卷的实际检查输出：缺题、非法值和总评已知得到不同动作，不是模型预测](reports/figures/readme/input_output.png)

图片来自实际检查函数对[六条手写示例](examples/reliability_inputs.csv)的输出。缺题、评分越界、总评已知分别处理；
“不适用 0”不会被静默当作空值。没有显示任何真实调查行，也没有虚构模型概率。

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
experience-reliability inspect-quality --input examples/reliability_inputs.csv --output artifacts/input_checks.csv
```

### 不安装，也可以看效果

[下载离线证据页](https://github.com/Fanwu-long/airline-satisfaction/releases/download/v2.0.0/evidence.html)，
用浏览器打开，切换模型、缺题场景、策略与复核成本。数值来自**已经完成的实验**，不是实时模型推理。

[![交互报告预览：自动接受率、每千条错误、复核负担与假设成本](reports/figures/explorer_preview.png)](https://github.com/Fanwu-long/airline-satisfaction/releases/download/v2.0.0/evidence.html)

页面只有聚合数据，离线运行，不上传问卷。GitHub 默认显示 HTML 源码，下载后才能交互。
[页面源码](research/experience_reliability/controlled_results/evidence.html)。

## 方法的优势，具体体现在哪里

### 1. 训练时考虑缺题，改善缺题输入的概率质量

共同预处理包括训练中位数填补和明确缺题指示。增强组每条记录看“完整＋15% 缺题”两个视图，
普通组看两份完整视图，控制预处理和训练行数，避免把差异误算成模型架构的优势。

![三个种子的平均NLL对比：缺题增强降低缺题NLL，同时完整输入代价也可见](reports/figures/readme/missingness_gain.png)

在**同一份 20,000 条留出、30% 评分模拟缺失**下，相对各自未增强流程，CatBoost 平均 NLL 降低 **32.6%**，
TabM 降低 **38.6%**。NLL 越低表示概率质量更好，**不是准确率提升了这些百分点**，也不是普遍模型排名。
完整输入 NLL 分别上升 7.8% 与 1.4%，所以增强不是无代价的全面提升。

| 流程 | 完整问卷 NLL ↓ | 30% 缺题 NLL ↓ |
|---|---:|---:|
| CatBoost，无增强 | 0.09976 | 0.24971 |
| CatBoost，有增强 | 0.10758 | 0.16818 |
| TabM，无增强 | 0.09542 | 0.25520 |
| TabM，有增强 | 0.09674 | 0.15657 |

同一划分上的三个训练种子均值，校准选择已冻结；不使用旧 teacher、外部 OOF 或测试选种子。
[协议](research/experience_reliability/CONTROLLED_V2.md) · [完整结果](research/experience_reliability/controlled_results/REPORT.zh-CN.md)

### 2. 不只报“错误少了”，还算人工工作量

接受记录错误率下降，可能只是拒绝了更多人。工具让**自动错误、实际接受率、复核量使用同一分母**，
并提供等接受量置信度诊断与明确的成本假设，避免把“几乎全部转人工”包装成成功。

![同一批记录上两个冻结策略的实际自动错误、复核量和假设成本](reports/figures/readme/review_tradeoff.png)

TabM 增强、30% 缺题时，置信度策略接受 85.77%，质量加置信度接受 14.24%。后者自动错误更少，
却带来更多复核；自动错误代价为 1、完美复核代价为 0.05 时，每条成本 **0.04496**，
高于置信度策略的 **0.02613**。**这里的优势是把决策代价透明化，不是证明质量门更优。**
成本不是实测金额或运营收益；零接受的条件错误写 **NA**，不是“零错误自动化”。

### 3. 找出总体高分遮住的可靠性缺口

官方 SFO 任务只用 2016 调查批次训练/校准，以 2017 年 2,688 条有效回答测试。
目标是**低总体机场评级（Q7ALL 1–3）**，不是旧问卷的“中立或不满意”。0 未答和 6 不适用分开编码。

![官方年度机场调查中LAC总体覆盖与低评级类别覆盖的差距](reports/figures/readme/annual_coverage_gap.png)

按类别检查揭示了总体覆盖率没暴露的问题。工具**发现了缺口，不代表已经解决缺口**。
预设非随机 APS 变体则全返回两个类别：覆盖 100%，却没有单标签信息，负结果也保留。

| 模型 | 2017 AUROC | NLL ↓ | LAC 总体覆盖 | LAC 低评级类覆盖 |
|---|---:|---:|---:|---:|
| 逻辑回归 | 0.9055 | 0.28581 | 90.51% | 66.18% |
| CatBoost | 0.9114 | 0.27231 | 90.29% | 63.35% |
| TabM | 0.9070 | 0.27782 | 91.01% | 68.40% |

[年度报告](research/sfo_transfer/results/REPORT.zh-CN.md) · [官方来源与哈希](research/sfo_transfer/source_manifest.json)

### 4. 实验与证据可复查，不依赖一个排行榜分数

拟合、调参、概率校准、保形校准与测试用途隔离；固定协议、源文件/划分哈希、种子、有效配置和数值核验
让首页主张能追溯到指标文件。失败组与代价不会被删掉。这提高了**可审计性与可复现性**，本身不等于外部有效性。

另有[机制合成数据](research/synthetic_mechanisms/README.md)：**9,500 个独立虚构 ID，含配对掩码共 18,500 行**，
用于控制 MCAR/MAR/MNAR 与机制变化；没有混入官方年度测试，也不伪装成真实旅客。

## 复现与扩展

```bash
# 先安装与硬件兼容的 PyTorch，再安装研究依赖：
python -m pip install -e ".[research,dev]"
# 需要已准备的源问卷；smoke不是“无需源数据的模拟”：
experience-reliability study --smoke --device cpu --out artifacts/my_smoke
# 不需要真实源问卷即可生成虚构机制数据：
experience-reliability synthetic-suite --out artifacts/my_synthetic_suite
```

在克隆根目录运行。见[功能命令指南](docs/FEATURES.md)、[安装与数据准备](docs/RESEARCH_USAGE.md)、
[环境说明](docs/ENVIRONMENTS.md)和[文档导航](docs/INDEX.md)。report 导出机器指标、CSV、图和 HTML，
叙事研究报告是单独撰写的解释，不是命令自动生成的故事。

## 论文依据与范围

基于 [CatBoost，NeurIPS 2018](https://arxiv.org/abs/1706.09516)、
[普通 TabM，ICLR 2025](https://arxiv.org/abs/2410.24210)、
[温度校准，ICML 2017](https://proceedings.mlr.press/v70/guo17a.html)和
[LAC／明确标注的非随机 APS 变体，NeurIPS 2020](https://arxiv.org/abs/2006.02544)。
这是受控应用与失效分析工具，不是新分类器或新定理。

- [研究故事](docs/RESEARCH_STORY.zh-CN.md)、[证据地图](docs/EVIDENCE_MAP.md)、[协议与结果](docs/INDEX.md#protocols-and-results)。
- [贡献指南](CONTRIBUTING.md)、[维护政策](MAINTENANCE.md)、[安全说明](SECURITY.md)、[版本记录](CHANGELOG.md)。
- 航空问卷来源仍未独立核实；SFO 只有两个历史年份、研究者定义的评级阈值和不完整抽样设计。
  不承诺因果服务改善、生产安全、未来年份/群体覆盖或经营收益。
- [比赛接口](docs/legacy/INDEX.md)明确隔离。当前树不含原始调查、逐人预测或旧模型文件，历史保留。
  代码 [MIT](LICENSE)，[数据遵循各自条款](data/README.md)。