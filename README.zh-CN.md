# ReviewFlow

[![Python](https://img.shields.io/badge/Python-3.10–3.14-356C8C)](pyproject.toml)
[![MIT](https://img.shields.io/badge/Code-MIT-00877e)](LICENSE)

**模型可以先处理有把握的消息；没把握的留给人，而且名额用完也不会偷偷放行。**

客服消息来得比人读得快。ReviewFlow 不替换分类器，而是给它补上复核名额、待处理队列和可追溯的人工决定。第一个实测场景是 77 类公开客服意图，不是航空满意度比赛，也不是银行审批。

[English](README.md) · [故事与证据](docs/REVIEWFLOW.zh-CN.md) · [评测协议](docs/reviewflow/BENCHMARK_PROTOCOL.md) · [原研究线](docs/RESEARCH.zh-CN.md)

> 本地原型。只监听 127.0.0.1，没有登录，不声称测得省时、紧急程度识别或生产可用性。被抽中队列上的人机一致率不是无偏准确率。

## 它做什么

| 步骤 | 发生什么 | 明确不做的事 |
|---|---|---|
| **导入分数或文本** | CSV/JSON 概率、手写演示，或由一个可信本地模型打分 | 上传模型文件、猜测缺失概率、把不合格的一行重新归一化 |
| **冻结策略** | 阈值、每批复核容量、可选随机抽检 | 因为队列满了就把弱分数或并列最高分自动放行 |
| **花掉名额** | 置信度低的先复核；超出的保持 `pending` | 有人标记无法判断后回收名额 |
| **记下人** | 确认、改到词表内的标签，或标记无法判断 | 覆盖原始预测，或把改正当成真值 |
| **导出** | 决定 CSV 和追加式事件 JSON | 把 SQLite 文件说成防篡改 |

![五个明确阶段：分数、冻结策略、队列状态、人工决定、本地审计](reports/figures/reviewflow/workflow.png)

## 3,080 条真实测试消息，模型具体少错在哪里

![同一批 3080 条消息：自动放行 2681 条但仍有 112 条错误；优先复核最没把握的 616 条则覆盖 257 个模型错误](reports/figures/reviewflow/outcome_comparison.png)

左图是风险目标：87% 的消息不必打开，自动发出的消息里有 4.18% 会错。右图是复核顺序：只看最没把握的 20%，就能碰到 84% 的模型错误，而随机抽同样多只能碰到 20%。人是否真的改对，数据里没有记录，所以右图不是省时或绩效结果。

证据来自 [BANKING77](https://aclanthology.org/2020.nlp4convai-1.5/) 上冻结的 TF-IDF 基线（Casanueva 等，ACL 2020；CC-BY 4.0）：77 个客服意图，训练 10,003 / 官方测试 3,080。测试集没有用来拟合模型、温度或阈值。[协议](docs/reviewflow/BENCHMARK_PROTOCOL.md)。

![在测试集之外选出的 5% 接受错误目标，在测试集上以 4.2% 错误自动接受 87% 的消息](reports/figures/reviewflow/risk_coverage.png)

在留出的策略划分上，为**接受错误率不超过 5%**选出的阈值，转到官方测试集后： **87.05%** 的消息自动发出，接受错误率 **4.18%**（Wilson 95% 区间 3.48–5.00%）。全部自动发出的错误率是 **9.94%**。

![复核置信度最低的 20%，能覆盖 84% 的模型错误；同样大小的随机队列只覆盖 20%](reports/figures/reviewflow/review_yield.png)

| 复核预算 | 低置信队列覆盖的模型错误 | 同样大小的随机队列 | 队列内错误率 |
|---:|---:|---:|---:|
| 5% | 33.01%（6.60×） | 5% | 65.58% |
| 10% | 55.56%（5.56×） | 10% | 55.19% |
| 20% | 83.99%（4.20×） | 20% | 41.72% |
| 30% | 92.48%（3.08×） | 30% | 30.63% |

图上的菱形是用真值算出的假设完美复核人，是上限，不是测得的节省。温度缩放不改变 90.06% 的准确率，却把测试集 ECE 从 0.1751 降到 0.0072，所以阈值挂在被检验过的概率上。[完整故事](docs/REVIEWFLOW.zh-CN.md)。

## 在本机运行

```bash
python -m pip install -e ".[reviewflow]"
python scripts/fetch_banking77.py
python -m reviewflow benchmark
python -m reviewflow serve --model artifacts/reviewflow/benchmark/model
```

打开 `http://127.0.0.1:8765`。没有模型文件时，分数导入和虚构演示仍然可用。BANKING77 原文留在被忽略的 `data/external/`；仓库只提交哈希和聚合结果。

![手写六条演示上的本地工作台](reports/figures/reviewflow/workbench.png)

![训练好的本地模型为一条消息打分：77 个意图，自动分流，原始预测保留](reports/figures/reviewflow/workbench-model.png)

截图来自这个工作台的真实本地会话，包含桌面和手机宽度，没有外部字体、CDN 或跨源请求。

## 流程背后的论文

| 想法 | 来源 | 在这里怎么体现 |
|---|---|---|
| 选择性预测 | [Geifman 与 El-Yaniv，NIPS 2017](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) | 只在开发集风险目标之上自动接受。不是他们的有限样本证书。 |
| 选择性训练 | [SelectiveNet，ICML 2019](https://proceedings.mlr.press/v97/geifman19a.html) | 作为后续方法引用。未实现。 |
| 学习延迟给专家 | [Mozannar 与 Sontag，ICML 2020](https://proceedings.mlr.press/v119/mozannar20b.html) | 需要本数据集没有的专家决定。 |
| 风险控制 | [Angelopoulos 等，ICLR 2024](https://iclr.cc/virtual/2024/poster/19529) | 说明为什么要报告期望风险。这里的数字是经验值加 Wilson 区间。 |
| 任务本身 | [Casanueva 等，ACL 2020](https://aclanthology.org/2020.nlp4convai-1.5/) | 77 个意图。不是紧急程度、部门、欺诈或支付审批。 |

## 范围

仓库还保留一条更早、独立的乘客体验研究：缺题、校准和复核成本。它不是 ReviewFlow 的输入。[研究概述](docs/RESEARCH.zh-CN.md) · [English](docs/RESEARCH.md) · [文档索引](docs/INDEX.md)。

乘客体验研究、历史比赛代码和这个复核台回答的是不同问题。不要把问卷 NLL、比赛分数或队列一致率互相当成证据。
