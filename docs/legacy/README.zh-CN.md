# 历史比赛版本快照

这是独立研究改造前的项目首页，仅保存历史，不作为新实验有效性或数据来源的证据。旧文档中的来源、无泄漏、可直接部署等表述未全部获验证。新的目标定义、正类与验证协议见 [研究入口](../../research/experience_reliability/README.md)。

---

![Airline Satisfaction](../../reports/figures/00_banner.png)

[![CI](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)](../../pyproject.toml)
[![MIT](https://img.shields.io/badge/license-MIT-1B998B)](../../LICENSE)

利用 21 个问卷与航班特征预测乘客满意度。Kaggle Playground S6E10 最终成绩为
**Public 0.96188 / Private 0.96238 ROC AUC**，排名 **164 / 3,734**。仓库包含可复现的
训练、融合、推理和服务代码。

## 结果

| 阶段 | 改动 | OOF AUC | Public LB | Private LB |
| --- | --- | ---: | ---: | ---: |
| Baseline | LightGBM，原始特征 | 0.95869 | 0.95802 | 0.95927 |
| T1 | + 原始数据目标编码 | 0.95967 | 0.95915 | 0.96021 |
| T2 | CatBoost，`Flight Distance` 作为类别特征 | 0.96025 | 0.96014 | 0.96069 |
| T3 | + 原始数据 teacher | 0.96067 | 0.96043 | 0.96104 |
| 自包含融合 | T3 + LightGBM + XGBoost | **0.96076** | — | — |
| G4 | + 公开 OOF 库（18 个成员） | **0.96218** | **0.96188** | **0.96238** |

自包含融合只依赖本仓库和数据；G4 使用了第三方公开 OOF 库，仓库未打包，可通过
`stack --external-oof` 复现。

![Model comparison](../../reports/figures/06_model_comparison.png)

## 方法

![Pipeline](../../reports/figures/00_pipeline.png)

比赛数据由公开的 Invistico Airlines 问卷合成。原始问卷以两种方式使用，均不接触
比赛标签：

1. **平滑目标编码**：每个特征取值映射到原始数据中的满意率，`alpha = 20`。
2. **原始数据 teacher**：在原始问卷上训练 LightGBM，将其预测作为 `ogp_lgb` 特征。

两个特征都只使用原始数据标签，因此交叉验证仍然有效。模型使用 5 折分层交叉验证
（seed 42），所有模型共享同一折划分；候选模型需同时提升 OOF AUC 并在至少 4/5 折
上提升。融合器按折在 logit 上拟合，最后用全部 OOF 重新拟合。

## 快速开始

```bash
git clone https://github.com/Fanwu-long/airline-satisfaction.git
cd airline-satisfaction
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev,api]"

# 将 Kaggle token 放到 ~/.kaggle/kaggle.json，并接受比赛规则
airline-satisfaction data --download
airline-satisfaction data

# 快速检查：20k 行、2 折、80 棵树
airline-satisfaction train --smoke --model all --artifacts artifacts_smoke
airline-satisfaction stack --artifacts artifacts_smoke

# 完整训练：LightGBM/XGBoost 几分钟，CatBoost 约 20 分钟
airline-satisfaction train --model all
airline-satisfaction stack --max-corr 0.9995
airline-satisfaction export
```

下载脚本会获取 `playground-series-s6e10` 和
`teejmahal20/airline-passenger-satisfaction`。仓库不包含比赛数据。

## 直接打分

仓库已包含导出的 CatBoost 模型，无需训练即可推理：

```bash
airline-satisfaction predict \
  --input examples/sample_passengers.csv \
  --output predictions.csv \
  --model-dir artifacts/model
```

| id | satisfaction | prediction |
| --- | ---: | ---: |
| demo-001 | 0.7408 | 1 |
| demo-002 | 0.0129 | 0 |
| demo-003 | 0.0483 | 0 |
| demo-004 | 0.9806 | 1 |
| demo-005 | 0.8414 | 1 |

输入使用比赛字段名，`id` 可选。更多示例见
[examples/README.md](../../examples/README.md)。

## API

```bash
uvicorn api.main:app --port 8000
curl -X POST "http://127.0.0.1:8000/predict" \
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

接口：`GET /model`、`POST /predict`、`POST /predict/batch`，以及用于文件上传的
`POST /predict/csv`。完整说明见 [docs/api.md](../../docs/api.md)。

## 目录

```text
airline-satisfaction/
├── src/airline_satisfaction/
│   ├── data.py            # 数据校验与下载
│   ├── features.py        # 目标编码、teacher、FeatureBuilder
│   ├── models.py          # LightGBM / XGBoost / CatBoost
│   ├── train.py           # OOF 训练与产物
│   ├── stack.py           # 按折 logit 融合
│   ├── predict.py         # 模型推理
│   ├── plots.py           # 图表
│   └── cli.py             # airline-satisfaction 命令
├── api/                   # FastAPI 服务与测试
├── examples/              # 示例乘客与 API 用法
├── tests/                 # 单元测试
├── notebooks/01_eda.ipynb # 已执行的 EDA
├── docs/                  # 方法、结果、模型卡、CLI、API
├── reports/               # 图表与 results.json
└── artifacts/model/       # 导出的 CatBoost 模型包
```

## 文档

| 文档 | 内容 |
| --- | --- |
| [方法](../../docs/methodology.md) | 数据、防泄漏特征、验证、融合 |
| [结果](../../docs/results.md) | 榜单、消融、被否决实验、校准 |
| [复现](../../docs/reproducing.md) | 命令、运行时间、产物、可选 G4 融合 |
| [CLI](../../docs/cli.md) | 命令与参数 |
| [API](../../docs/api.md) | 接口、请求/响应、错误码 |
| [模型卡](../../docs/model_card.md) | 适用范围、局限、伦理 |
| [数据字典](../../docs/data_dictionary.md) | 字段与派生特征 |
| [Notebook](../../notebooks/01_eda.ipynb) | 带输出的 EDA |

## 说明

* 比赛数据为合成数据，原始问卷来自不同人群；上线前需要重新验证。
* 模型以 ROC AUC 为目标，概率需校准后才能当作绝对风险。
* G4 依赖第三方公开 OOF 库；自包含融合的 OOF 为 0.96076。
* 代码使用 MIT 许可；数据遵循 Kaggle 条款，仓库不再分发。
