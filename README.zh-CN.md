# ReviewFlow

[![CI](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10–3.14-356C8C)](pyproject.toml)
[![MIT](https://img.shields.io/badge/Code-MIT-00877e)](LICENSE)

**ReviewFlow 用冻结的阈值和固定复核名额给模型分数分流。名额用完，没把握的消息就等着，不会自动发出。**

一条消息进来，模型说「卡片无法使用」，置信度 0.52。直接发出大约一半机会是错的，而且没人会知道。ReviewFlow 把它放进今天的复核队列。人改判后，原始建议仍留在记录里。

在 3,080 条未参与调参的客服测试消息上，2,681 条可以不打开，点估计有 112 条会错；被拦下的 399 条里有 194 条是真错。

[English](README.md) · [五分钟启动](docs/QUICKSTART.md) · [浏览器演示](docs/demo.html) · [方法与结果](docs/REVIEWFLOW.zh-CN.md) · [协议](docs/reviewflow/BENCHMARK_PROTOCOL.md) · [原研究线](docs/RESEARCH.zh-CN.md)

> 只监听 127.0.0.1，没有登录。这次基准测的是模型分数和队列排序。[边界](docs/reviewflow/BENCHMARK_PROTOCOL.md#9-known-limits)。

## 它做什么

| 步骤 | 发生什么 |
|---|---|
| **导入分数或文本** | CSV/JSON 概率、手写演示，或由一个可信本地模型打分 |
| **冻结策略** | 阈值、每批复核容量、可选随机抽检 |
| **花掉名额** | 置信度低的先复核；超出的保持 `pending` |
| **记下人** | 确认、改到词表内的标签，或标记无法判断 |
| **导出** | 决定 CSV 和追加式事件 JSON |

`src/reviewflow/engine.py` 里的硬约束：不上传模型、不猜缺失概率、不把不合格行重新归一化、队列满了也不自动放行、`unable` 之后不回收名额、不覆盖原始预测。事件日志在应用层只追加；SQLite 文件本身，所有者可以直接改。

![五个明确阶段：分数、冻结策略、队列状态、人工决定、本地审计](reports/figures/reviewflow/workflow.png)

## 3,080 条测试消息上的结果

![同一批 3080 条消息：自动放行 2681 条但仍有 112 条错误；优先复核最没把握的 616 条则覆盖 257 个模型错误](reports/figures/reviewflow/outcome_comparison.png)

左图：2,681 条（87.05%）不必打开，其中 112 条会错（4.18%，Wilson 95% 3.483%–5.003%）。上界略高于 5% 目标，只有点估计达标。右图：从全部 3,080 条里复核最没把握的 20%，覆盖 84% 的模型错误。两图分母不同，数字不相乘。

模型是 [BANKING77](https://aclanthology.org/2020.nlp4convai-1.5/) 上冻结的 TF-IDF 基线（Casanueva 等，ACL 2020；CC-BY 4.0）：77 个客服意图，训练 10,003 / 官方测试 3,080。测试集没有用来拟合向量化器、温度或阈值。[协议](docs/reviewflow/BENCHMARK_PROTOCOL.md)。

![在留出的策略划分上选出的 5% 接受错误目标，在测试集上以 4.2% 错误自动接受 87% 的消息](reports/figures/reviewflow/risk_coverage.png)

策略划分上按「接受错误率不超过 5%」选出阈值 τ = 0.685。官方测试集自动发出 **87.05%**，接受错误率 **4.18%**（112 / 2,681），精确 Wilson 95% 区间 **3.483%–5.003%**，结果文件里的四位小数显示为 5.00%。全部自动发出的错误率是 **9.94%**。

这个阈值拦下 **399** 条。假设复核全部改对，整批剩余错误率降到 **3.64%**；只复核其中最没把握的 200 或 100 条，剩余错误率分别为 **5.97%** 和 **7.76%**。这些是该策略下的名额选择，和下面从全部 3,080 条里抽 20% 的实验分母不同。

![冻结阈值拦下的 399 条：全部复核、复核一半、复核四分之一后的剩余错误](reports/figures/reviewflow/threshold_review.png)

![复核置信度最低的 20%，能覆盖 84% 的模型错误；同样大小的随机队列只覆盖 20%](reports/figures/reviewflow/review_yield.png)

| 复核预算 | 低置信队列覆盖的模型错误 | 同样大小的随机队列 | 队列内错误率 |
|---:|---:|---:|---:|
| 5% | 33.01%（6.60×） | 5% | 65.58% |
| 10% | 55.56%（5.56×） | 10% | 55.19% |
| 20% | 83.99%（4.20×） | 20% | 41.72% |
| 30% | 92.48%（3.08×） | 30% | 30.63% |

图上的菱形是用真值算出的完美复核人上限，本次没有真人复核数据。温度缩放不改变 90.06% 的准确率，把测试集 ECE 从 0.1751 降到 0.0072。[方法与结果](docs/REVIEWFLOW.zh-CN.md)。

## 在本机运行

```bash
python -m pip install -e ".[reviewflow]"
python scripts/fetch_banking77.py
python -m reviewflow benchmark
python -m reviewflow serve --model artifacts/reviewflow/benchmark/model
```

核对已发布数字：

```bash
python scripts/fetch_banking77.py
python scripts/verify_reviewflow.py
```

第二条命令会重新训练 CPU 基线，并逐字段比对已发布结果；`fit_seconds`、`generated_at` 和 `runtime` 不参与比对。协议标签：[`protocol-reviewflow-v1`](https://github.com/Fanwu-long/airline-satisfaction/releases/tag/protocol-reviewflow-v1)。证据发布：[`evidence-reviewflow-v1`](https://github.com/Fanwu-long/airline-satisfaction/releases/tag/evidence-reviewflow-v1)。

打开 `http://127.0.0.1:8765`。没有模型文件时，分数导入和手写演示仍然可用。不想安装可以直接打开 [浏览器静态演示](docs/demo.html)：六条手写消息，确认、改正和无法判断只保存在本地浏览器。BANKING77 原文留在被忽略的 `data/external/`；仓库只提交哈希和聚合结果。

![手写六条演示上的本地工作台](reports/figures/reviewflow/workbench.png)

![训练好的本地模型为一条消息打分：77 个意图，自动分流，原始预测保留](reports/figures/reviewflow/workbench-model.png)

截图来自这个工作台的真实本地会话，包含桌面和手机宽度，没有外部字体、CDN 或跨源请求。

## 参考文献

| 想法 | 来源 | 在这里的用途 |
|---|---|---|
| 选择性预测 | [Geifman 与 El-Yaniv，NIPS 2017](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) | 在开发集风险目标之上自动接受 |
| 选择性训练 | [SelectiveNet，ICML 2019](https://proceedings.mlr.press/v97/geifman19a.html) | 作为后续方法引用 |
| 学习延迟给专家 | [Mozannar 与 Sontag，ICML 2020](https://proceedings.mlr.press/v119/mozannar20b.html) | 需要本数据集没有的专家决定 |
| 风险控制 | [Angelopoulos 等，ICLR 2024](https://iclr.cc/virtual/2024/poster/19529) | 经验接受错误率加 Wilson 区间 |
| 任务本身 | [Casanueva 等，ACL 2020](https://aclanthology.org/2020.nlp4convai-1.5/) | 77 个客服意图 |

有限样本证书、SelectiveNet 的联合训练、conformal 风险控制，以及紧急程度与部门标签，都不在这个原型的范围内；见[边界](docs/reviewflow/BENCHMARK_PROTOCOL.md#9-known-limits)。

## 更早的工作

乘客体验可靠性研究（v2.0.0）和最初的比赛管线（v1.0.0）仍保留在 [docs/INDEX.md](docs/INDEX.md)，它们和这次基准回答的是不同问题。

[研究概述](docs/RESEARCH.zh-CN.md)
