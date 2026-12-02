# Legacy competition snapshot

This is the pre-research project page, retained for provenance, not evidence of the new study. Historical source/independence/deployment statements are not all verified. The new target direction and validation protocol are documented in the [research entry point](../../research/experience_reliability/README.md).

---

![Airline Satisfaction](../../reports/figures/00_banner.png)

[![CI](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)](../../pyproject.toml)
[![MIT](https://img.shields.io/badge/license-MIT-1B998B)](../../LICENSE)

Predicts whether an airline passenger is satisfied from 21 survey and flight
features. The final Kaggle Playground S6E10 submission scored **0.96188 public /
0.96238 private ROC AUC**, ranking **164 / 3,734**. This repository is a
reproducible package for training, stacking, inference, and serving the model.

## Results

| Stage | Change | OOF AUC | Public LB | Private LB |
| --- | --- | ---: | ---: | ---: |
| Baseline | LightGBM, raw features | 0.95869 | 0.95802 | 0.95927 |
| T1 | + original-data target rates | 0.95967 | 0.95915 | 0.96021 |
| T2 | CatBoost + `Flight Distance` categorical | 0.96025 | 0.96014 | 0.96069 |
| T3 | + original-only teacher | 0.96067 | 0.96043 | 0.96104 |
| In-house stack | T3 + LightGBM + XGBoost | **0.96076** | — | — |
| G4 | + public OOF library (18 members) | **0.96218** | **0.96188** | **0.96238** |

The in-house stack is fully reproducible from the data and code here. The G4 row
used a third-party public OOF library that is not bundled; the
`stack --external-oof` command documents how to reproduce it.

![Model comparison](../../reports/figures/06_model_comparison.png)

## Approach

![Pipeline](../../reports/figures/00_pipeline.png)

The competition data is synthetic and derived from the public Invistico Airlines
survey. The original survey is used in two ways, both fitted without competition
labels:

1. **Smoothed target rates.** Every feature value maps to a satisfaction rate from
   the original data, with smoothing `alpha = 20` and a fallback to the original
   positive rate.
2. **Original-only teacher.** A LightGBM model is trained on the original survey;
   its probability on each competition row is added as `ogp_lgb`.

Neither transform depends on the competition target, so cross-validation remains
valid. The two features account for most of the gain over a raw-feature baseline.

Models are trained with 5-fold stratified cross-validation (seed 42), sharing one
fold assignment. A candidate is kept only when it improves OOF AUC and wins at least
four of five folds. The stack is fitted fold-wise on logits, then refit on all OOF
rows for the test prediction.

## Quickstart

```bash
git clone https://github.com/Fanwu-long/airline-satisfaction.git
cd airline-satisfaction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,api]"

# Put a Kaggle token in ~/.kaggle/kaggle.json and accept the competition rules.
airline-satisfaction data --download
airline-satisfaction data

# Fast check: 20k rows, 2 folds, 80 trees
airline-satisfaction train --smoke --model all --artifacts artifacts_smoke
airline-satisfaction stack --artifacts artifacts_smoke

# Full run: LightGBM and XGBoost take minutes; CatBoost takes about 20 minutes
airline-satisfaction train --model all
airline-satisfaction stack --max-corr 0.9995
airline-satisfaction export
```

The downloader fetches `playground-series-s6e10` and
`teejmahal20/airline-passenger-satisfaction`. Competition data is not committed.

## Score a CSV

The repository includes an exported CatBoost bundle, so inference works without
downloading the training data:

```bash
airline-satisfaction predict \
  --input examples/sample_passengers.csv \
  --output predictions.csv \
  --model-dir artifacts/model
```

Example output:

| id | satisfaction | prediction |
| --- | ---: | ---: |
| demo-001 | 0.7408 | 1 |
| demo-002 | 0.0129 | 0 |
| demo-003 | 0.0483 | 0 |
| demo-004 | 0.9806 | 1 |
| demo-005 | 0.8414 | 1 |

The input uses the competition column names; `id` is optional. See
[examples/README.md](../../examples/README.md) for details.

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

Endpoints: `GET /model`, `POST /predict`, `POST /predict/batch`, and
`POST /predict/csv` for file uploads. Full reference: [docs/api.md](../../docs/api.md).

## Layout

```text
airline-satisfaction/
├── src/airline_satisfaction/
│   ├── data.py            # schema validation and download
│   ├── features.py        # target rates, teacher, FeatureBuilder
│   ├── models.py          # LightGBM, XGBoost, CatBoost
│   ├── train.py           # OOF training and artifacts
│   ├── stack.py           # fold-wise logit stacking
│   ├── predict.py         # inference from a model bundle
│   ├── plots.py           # figures
│   └── cli.py             # airline-satisfaction <command>
├── api/                   # FastAPI service and tests
├── examples/              # sample passengers and API examples
├── tests/                 # 22 unit tests
├── notebooks/01_eda.ipynb # executed exploratory analysis
├── docs/                  # methodology, results, model card, CLI, API
├── reports/               # figures and results.json
└── artifacts/model/       # exported CatBoost bundle
```

## Documentation

| Document | Contents |
| --- | --- |
| [Methodology](../../docs/methodology.md) | Data, leakage-safe features, validation, stacking |
| [Results](../../docs/results.md) | Leaderboard, ablation, rejected experiments, calibration |
| [Reproducing](../../docs/reproducing.md) | Commands, runtime, artifact layout, optional G4 stack |
| [CLI](../../docs/cli.md) | Command reference and options |
| [API](../../docs/api.md) | Endpoints, payloads, errors |
| [Model card](../../docs/model_card.md) | Intended use, limitations, ethics |
| [Data dictionary](../../docs/data_dictionary.md) | Columns and derived features |
| [Notebook](../../notebooks/01_eda.ipynb) | EDA with figures and outputs |

## Notes

* The competition data is synthetic and the original survey comes from a different
  population. Validate the model before operational use.
* The model is trained for ranking (ROC AUC); calibrate probabilities before treating
  them as absolute risk.
* The G4 score depends on a third-party public OOF library. The self-contained stack
  reaches 0.96076 OOF.
* Code is MIT licensed. Data remains subject to the Kaggle competition and dataset
  terms and is not redistributed.
