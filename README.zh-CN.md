![Passenger Experience Reliability](reports/figures/research_header.svg)

# 乘客体验可靠性分析

**一份不完整的问卷，什么时候不该被模型自动判定？**

项目研究体验问卷缺题、概率校准与转人工的代价。航空问卷控制实验预测“中立或不满意”；
官方SFO年度试验另行预测“较低总体机场评级”，不把登机前机场体验混叫飞行后航空满意度。
两条任务都假设总评不可用；总评已经填写时直接读答案，模型估计不能冒充受访者真实回答。

[English](README.md) · [研究故事](docs/RESEARCH_STORY.zh-CN.md) ·
[受控协议](research/experience_reliability/CONTROLLED_V2.md) ·
[离线证据页面](research/experience_reliability/controlled_results/evidence.html)

> 当前是本地研究分支，不是生产服务。比赛版本保留在[历史说明](docs/legacy/INDEX.md)，
> 不再用排行榜定义项目价值，也不把旧模型当作新实验的部署模型。

## 让项目转向的不是更高分，而是一次失效

首轮完整问卷AUROC约0.994，但同时缺失wifi、在线预订、在线登机评分后，原始CatBoost流程
仍自动接受99.81%的记录，其中56.02%判断错误。高置信度没有提醒系统停下来。

最初TabM看似更抗缺题，但一项事后诊断发现：给CatBoost加上训练中位数填补，就恢复了大部分差距。
因此不能把结果讲成“先进架构击败传统模型”。我们保留了这一反转，再做共同预处理的受控实验。

[首轮探索](research/experience_reliability/results/REPORT.zh-CN.md)、
[事后诊断](research/experience_reliability/POSTHOC_DIAGNOSTIC.md)、
[第二轮预声明协议](research/experience_reliability/CONTROLLED_V2.md)三类证据分别保留。

## 控制条件后，改善仍有代价

两个模型共享训练中位数填补和14项缺题指示；分别比较两份完整视图与“完整+15%缺题”视图。
四组、三个训练种子，在pilot未使用的20,000条同来源留出记录上评估。
训练、调参、概率校准、保形校准、测试用途隔离，不使用比赛数据、旧teacher或外部OOF。

| 流程 | 完整问卷NLL ↓ | 30%缺题NLL ↓ |
|---|---:|---:|
| CatBoost，无缺题增强 | 0.09976 | 0.24971 |
| CatBoost，有缺题增强 | 0.10758 | 0.16818 |
| TabM，无缺题增强 | 0.09542 | 0.25520 |
| TabM，有缺题增强 | 0.09674 | 0.15657 |

以上为固定划分下三个训练种子的均值。增强改善了模拟缺题情况，但完整问卷表现略有退化。
不是任一模型的最优性能，也不代表跨数据集验证。

## “更安全”的规则也可能不划算

预先设定：14项评分至少回答12项，并通过调参集确定的置信度阈值才自动接受。
规则容易解释，但在30%缺题时，以TabM增强流程为例：

| 策略 | 自动接受率 | 接受记录错误率 |
|---|---:|---:|
| 冻结置信度阈值 | 85.77% | 2.22% |
| 质量规则＋置信度 | 14.24% | 1.46% |
| 同接受数量的置信度排序对照* | 14.24% | 0.012% |

*最后一行是回看测试置信度的等接受量诊断，不是可直接部署的固定阈值，不用于反调质量规则。*

若假设自动错误代价为1、完美人工复核代价为0.05，质量联合规则每条成本0.04496，
高于置信度策略的0.02613。它减少了自动错误，却可能花掉更多复核成本；这些并非实测金额或经营收益。

三项数字服务全缺时，质量规则按定义把全部记录转人工：**复核率100%，接受错误率NA，不是0。**

因此我们把输入检查、模型补强与是否自动判断拆开研究，而不是用一个分数或阈值替代所有问题。

## 官方数据：另外做一项真正跨年的机场调查试验

已从DataSF取得官方SFO2016/2017 CSV、元数据和两年码本，分别3,087/2,831条，
有效总体评分2,919/2,688条。元数据声明PDDL1.0，不是CC0。两年共有14个同义Q7分项。
重新定义任务为“低总体机场评级（Q7ALL1..3）”，不把它混叫航空公司“不满意”。0未答与6不适用分开编码。

2016按调查批次隔离训练/调参/校准，2017只测试，未使用旧模型、比赛数据或合成记录：

| 模型 | 2017 AUROC | NLL ↓ | LAC总体覆盖 | LAC低评级类覆盖 |
|---|---:|---:|---:|---:|
| 逻辑回归 |0.9055 |0.28581 |90.51% |66.18% |
| CatBoost |0.9114 |0.27231 |90.29% |63.35% |
| TabM |0.9070 |0.27782 |91.01% |68.40% |

**总体覆盖接近90%，并不代表低评级人群也有90%覆盖。**预设非随机APS变体则全部返回两个类别，
覆盖100%但没有单标签区分力。这些负结果没有被事后换方法掩盖。
详见[年度研究](research/sfo_transfer/README.md)、[报告](research/sfo_transfer/results/REPORT.zh-CN.md)
和[官方来源清单](research/sfo_transfer/source_manifest.json)。

另提供[明确合成的机制数据](research/synthetic_mechanisms/README.md)，支持MCAR/MAR/MNAR压力测试。
它们是虚构样本，不是生成真实旅客，也未混入官方年度验证。

## 无需数据或模型，先检查一张问卷

```bash
pip install -e .
python -m airline_satisfaction.research.cli inspect-quality --input examples/reliability_inputs.csv
```

示例覆盖完整、两项缺题、数字服务全缺、总评已知、不适用0和非法评分。
工具只说明输入原因，不加载预测模型，不输出概率，也不承诺可靠性。[示例说明](examples/README.md)

## 复现实验

```bash
# 先安装与硬件兼容的PyTorch，再安装研究依赖
pip install -e ".[research,dev,api]"
python -m airline_satisfaction.research.cli study --smoke --out artifacts/my_smoke
python -m airline_satisfaction.research.cli study --out artifacts/my_controlled_run
python -m airline_satisfaction.research.cli report --run artifacts/my_controlled_run --out reports/my_report
```

需要data/original下的源问卷，校验源文件哈希；不需要参加比赛或提交榜单。
原始记录与逐行预测保持gitignored，已完成结果不静默覆盖。[详细使用](docs/RESEARCH_USAGE.md)

打开生成的evidence.html即可切换场景、模型、策略和复核成本。它展示的是**已经完成实验的汇总**，
不是伪实时推理界面，也不会把问卷传到外部服务器。

## 论文依据

- [CatBoost，NeurIPS 2018](https://arxiv.org/abs/1706.09516)：强树模型基线。
- [TabM，ICLR 2025](https://arxiv.org/abs/2410.24210)：官方实现的小配置，非TabM†、非完整论文预算复现。
- [Guo等，ICML 2017](https://proceedings.mlr.press/v70/guo17a.html)：温度校准，并与sigmoid/isotonic/identity比较。
- [Romano等，NeurIPS 2020](https://arxiv.org/abs/2006.02544)：LAC与明确标注的非随机inclusive-score APS变体。

本项目没有提出新分类器或新保形理论。目前的贡献是受控失效分析、可复查对比和明确的决策账本。
边际集合覆盖不等于接受子集准确率；缺题变化也会破坏交换性条件。

## 证据与边界

- [第二轮结果报告](research/experience_reliability/controlled_results/REPORT.zh-CN.md)
- [离线证据页面](research/experience_reliability/controlled_results/evidence.html)
- [完整研究故事](docs/RESEARCH_STORY.zh-CN.md) / [证据地图](docs/EVIDENCE_MAP.md)
- [冻结协议](research/experience_reliability/CONTROLLED_V2.md) / [配置](research/experience_reliability/controlled_v2.json)
- [外部数据访问审计](research/experience_reliability/EXTERNAL_DATA_AUDIT.md)
- [比赛历史](docs/legacy/INDEX.md)

数据采集机构、年份、航空公司未独立核实。新留出集对pilot是新的，但同来源且旧比赛teacher历史上
使用过该来源标签；本轮完全不加载旧模型，也不能称之为历史未暴露的外部验证。
缺题是模拟，人工复核准确率、时间和金额未实测。

SFO官方数据现已取得，完成了单独定义的机场评级跨年任务，不是旧航空模型外测。
只有两个历史年份，批次bootstrap不等于完整调查设计方差；排除无效总评后的非应答偏差、
未来年份及低评级群体的可靠性仍未得到保证。先前403与后续成功下载过程均有记录。

代码[MIT许可](LICENSE)，数据遵循各自条款。没有因果服务优化、经营收益、跨航司泛化或SOTA承诺。
