<div align="center">

# ✈️ 航空乘客满意度预测

**Kaggle Playground S6E10 · 防泄漏的表格机器学习流水线**

[![CI](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-1B998B.svg)](LICENSE)
[![Kaggle](https://img.shields.io/badge/Kaggle-S6E10-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/playground-series-s6e10)

**Private LB ROC AUC 0.96238** · **164 / 3,734** · **前 4.4%**

[English](README.md) · [结果](#结果) · [方法](#方法) · [快速开始](#快速开始) · [API](#api)

</div>

![模型进展](reports/figures/06_model_comparison.png)

## 项目简介

根据 21 个问卷与航班特征，预测航空乘客是否满意。这是我在 Kaggle Playground
**S6E10** 比赛工作区的整理与重构版本：不是一堆 notebook，而是一个带数据校验、
单元测试、CI、可部署 API 和完整实验记录的 Python 包。

真正有意思的地方是**额外信号从哪里来**。比赛数据由公开的 **Invistico Airlines**
原始问卷合成而来。把原始数据直接拼进训练集收益有限；更有效的做法是把原始标签变成
**不泄漏比赛标签的特征**：

* 平滑的逐值目标编码（`orig_rate__*`）；
* 只在原始数据上训练的 **teacher** 模型，其预测（`ogp_lgb`）作为特征。

这两个特征都没有见过任何比赛标签，因此交叉验证仍然诚实。

| | |
| --- | --- |
| **任务** | 二分类（ROC AUC） |
| **训练 / 测试** | 699,635 / 299,844 行 |
| **特征** | 21 个原始特征 + 22 个原始数据目标编码 + 1 个 teacher 分数 |
| **模型** | LightGBM、XGBoost、CatBoost、按折 logistic 融合 |
| **最终比赛成绩** | **Public 0.96188 / Private 0.96238** |
| **可复现的自包含融合** | **OOF 0.96076**（不依赖外部 OOF 库） |

## 结果

| 阶段 | 改动 | OOF AUC | Public LB | Private LB |
| --- | --- | ---: | ---: | ---: |
| Baseline | LightGBM，原始特征 | 0.95869 | 0.95802 | 0.95927 |
| T1 | + 原始数据逐值目标编码 | 0.95967 | 0.95915 | 0.96021 |
| T2 | CatBoost，`Flight Distance` 作为类别特征 | 0.96025 | 0.96014 | 0.96069 |
| T3 | + 原始数据 teacher（`ogp_lgb`） | 0.96067 | 0.96043 | 0.96104 |
| 自包含融合 | T3 + LightGBM + XGBoost，logit 融合 | **0.96076** | — | — |
| **G4** | + 公开 OOF 库（18 个成员） | **0.96218** | **0.96188** | **0.96238** |

每个被接受的阶段都在 **5/5 折**上优于前一阶段。Private 分数高于 Public，说明最终
融合没有对 Public 榜单过拟合。

> **可复现性说明**：T1–T3 和自包含融合完全可复现；最后一行 **G4** 使用了第三方公开
> OOF 库，仓库中没有打包（体积大、属于其他 Kaggle 用户）。下载该库后可用
> `stack --external-oof` 复现 G4。详见 [docs/results.md](docs/results.md)。

## 方法

```mermaid
flowchart LR
    A[比赛 train/test] --> V[Schema 校验]
    O[Invistico 原始问卷] --> R[平滑目标编码]
    O --> T[LightGBM teacher]
    V --> F[FeatureBuilder]
    R --> F
    T --> F
    F --> L[LightGBM]
    F --> X[XGBoost]
    F --> C[CatBoost]
    L --> S[按折 logistic 融合]
    X --> S
    C --> S
    S --> P[提交 / API]
```

### 核心公式

对特征 `c` 的取值 `v`：

```text
             sum_{i in O, x_ic = v} y_i  +  alpha * y_bar_O
rate_c(v) = -------------------------------------------------
                  count_{i in O, x_ic = v}  +  alpha
```

其中 `alpha = 20`，`y_bar_O = 0.43446`。Teacher 是在原始数据上训练的 LightGBM
（800 棵树，lr 0.03，63 叶；在原始数据上 AUC **0.99873**），其预测作为 `ogp_lgb`。

为什么不会泄漏：

1. 目标编码和 teacher 只用**原始数据标签**拟合；
2. 原始数据行与比赛数据行不重叠；
3. 交叉验证只划分比赛数据行，特征与折划分无关。

### 验证门槛

候选模型必须同时满足 **OOF AUC 提升** 和 **至少 4/5 折提升**。研究阶段还使用相关性
门槛（`corr < 0.995`）拒绝近似重复模型。这挡掉了两个视角、RealMLP、对比排序等
“单模很强但融合无增益”的方案。详见
[docs/competition_journey.md](docs/competition_journey.md)。

## 快速开始

```bash
git clone https://github.com/Fanwu-long/airline-satisfaction.git
cd airline-satisfaction

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev,api]"

# 1. 把 Kaggle token 放到 ~/.kaggle/kaggle.json，接受比赛规则后：
airline-satisfaction data --download
airline-satisfaction data                    # 校验 schema

# 2. 快速冒烟测试（约 1 分钟，20k 行、2 折）
airline-satisfaction train --smoke --model all
airline-satisfaction stack --artifacts artifacts_smoke

# 3. 完整流程（LightGBM/XGBoost 很快；CatBoost 在 CPU 上约 20 分钟）
airline-satisfaction train --model all
airline-satisfaction stack --max-corr 0.9995
airline-satisfaction export

# 4. 图表与 notebook
airline-satisfaction figures
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

数据不会提交到仓库。下载脚本会获取：

* `playground-series-s6e10` —— 比赛 train/test；
* `teejmahal20/airline-passenger-satisfaction` —— 原始问卷数据。

## 项目结构

```text
airline-satisfaction/
├── src/airline_satisfaction/
│   ├── config.py          # schema、常量、路径
│   ├── data.py            # 校验、下载、加载
│   ├── features.py        # 目标编码、teacher、FeatureBuilder
│   ├── models.py          # LightGBM / XGBoost / CatBoost
│   ├── cv.py              # 全模型共享的折划分
│   ├── metrics.py         # AUC、ECE、KS、bootstrap、lift
│   ├── train.py           # OOF 训练与产物
│   ├── stack.py           # 按折 logit 融合与防泄漏检查
│   ├── predict.py         # 从模型包推理
│   ├── deploy.py          # 导出 artifacts/model
│   ├── plots.py           # EDA 与模型图
│   └── cli.py             # airline-satisfaction <command>
├── api/                   # FastAPI 服务与测试
├── tests/                 # 20 个单元测试
├── notebooks/01_eda.ipynb # 已执行的探索性分析
├── docs/                  # 方法、结果、模型卡、数据字典
├── reports/figures/       # README 中使用的图表
├── Dockerfile
└── .github/workflows/ci.yml
```

## API

```bash
uvicorn api.main:app --port 8000
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @docs/example_passenger.json
```

```json
{
  "satisfaction_probability": 0.271119,
  "satisfied": false,
  "threshold": 0.5,
  "model": "catboost"
}
```

交互式文档：<http://127.0.0.1:8000/docs>。服务读取
`AIRLINE_MODEL_DIR`（默认 `artifacts/model`）。

## 工程细节

* **训练与推理共用一条特征路径**：`FeatureBuilder` 会一起打包进模型目录，避免
  CLI/API 与训练逻辑悄悄分叉。
* **输入校验**：列名、id 唯一性、评分范围、目标编码都有检查。
* **共享折**：所有模型与融合器都使用同一个 `folds.npy`；外部 OOF 融合会校验
  `folds_seed42.npy`，折不匹配直接拒绝。
* **诚实的指标**：OOF AUC、log loss、Brier、ECE、KS、top-decile lift、bootstrap
  置信区间全部写入 `artifacts/metrics`。
* **有测试**：20 个单元测试、Ruff lint/format、GitHub Actions（Python 3.10/3.12）。
* **可部署**：CLI、FastAPI、Dockerfile、可导出的模型包。

## 我学到的

1. **外部数据是特征工程问题，不是拼接问题。** 行级拼接弱于目标编码 + teacher。
2. **要验证融合，而不只是验证单模。** 一个 0.960 的模型如果与现任模型相关性
   0.999，可能毫无价值。
3. **门槛比感觉可靠。** 按折提升与相关性检查避免了 Public LB 过拟合。
4. **最后 0.003 要诚实。** 收益都在小数点后第 4–5 位；可复现性比刷榜更重要。

## 文档

| 文档 | 内容 |
| --- | --- |
| [方法论](docs/methodology.md) | 防泄漏目标编码、teacher、模型、融合公式 |
| [结果](docs/results.md) | 榜单、消融、被否决的实验 |
| [复现](docs/reproducing.md) | 命令、运行时间、产物、可选 G4 融合 |
| [模型卡](docs/model_card.md) | 适用范围、局限、伦理 |
| [数据字典](docs/data_dictionary.md) | 字段、范围、派生特征 |
| [比赛历程](docs/competition_journey.md) | 时间线、门槛、经验教训 |
| [Notebook](notebooks/01_eda.ipynb) | 带输出的 EDA |

## 局限

* 比赛数据是**合成数据**，原始问卷也来自不同的人群；上线前必须重新验证。
* 模型以 **ROC AUC** 为目标，概率需要校准后才能当作绝对风险。
* G4 依赖**第三方公开 OOF 库**；自包含流水线略低（OOF 0.96076）。
* 这不是因果模型：评分与满意度相关，不代表提高评分一定带来满意度。

## 引用

```bibtex
@misc{long2026airline,
  title  = {Airline Satisfaction: a leakage-safe tabular pipeline for Kaggle Playground S6E10},
  author = {Long, Fanwu},
  year   = {2026},
  url    = {https://github.com/Fanwu-long/airline-satisfaction}
}
```

## 许可

代码：[MIT](LICENSE)。数据：遵循 Kaggle 比赛与数据集条款，仓库不再分发数据。

---

<div align="center">
作者 <a href="https://github.com/Fanwu-long">Fanwu Long</a> · Kaggle
<a href="https://www.kaggle.com/fanwulong">fanwulong</a>
</div>
