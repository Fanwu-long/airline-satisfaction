<div align="center">

# ✈️ Airline Satisfaction

**Leakage-safe tabular machine learning for Kaggle Playground S6E10**

[![CI](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-1B998B.svg)](LICENSE)
[![Kaggle](https://img.shields.io/badge/Kaggle-S6E10-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/playground-series-s6e10)

**0.96238 private ROC AUC** · **164 / 3,734** · **top 4.4%**

[Results](#results) · [Method](#method) · [Quickstart](#quickstart) · [API](#api) · [Documentation](#documentation) · [中文](README.zh-CN.md)

</div>

![Model progression](reports/figures/06_model_comparison.png)

## Overview

This repository predicts whether an airline passenger is satisfied from 21 survey and
flight features. It is the cleaned, reproducible version of my Kaggle Playground
**S6E10** workspace — not a notebook dump, but a small Python package with validation,
tests, CI, a deployable API, and a documented research trail.

The interesting part is **where the extra signal comes from**. The competition data is
synthetic and derived from the public **Invistico Airlines** survey. Naively
concatenating the original rows does not help much; the winning move is to turn the
original labels into **leakage-safe features**:

* smoothed per-value target rates (`orig_rate__*`), and
* an **original-only teacher** whose predictions (`ogp_lgb`) are used as a feature.

Neither feature ever sees a competition label, so cross-validation stays honest.

| | |
| --- | --- |
| **Task** | Binary classification (ROC AUC) |
| **Train / test** | 699,635 / 299,844 rows |
| **Features** | 21 raw + 22 original-data rates + 1 teacher score |
| **Models** | LightGBM, XGBoost, CatBoost, fold-wise logistic stack |
| **Final competition score** | **0.96188 public / 0.96238 private** |
| **Reproducible in-house stack** | **0.96076 OOF** (no external OOF library) |

## Results

| Stage | What changed | OOF AUC | Public LB | Private LB |
| --- | --- | ---: | ---: | ---: |
| Baseline | LightGBM, raw features | 0.95869 | 0.95802 | 0.95927 |
| T1 | + original-data target rates | 0.95967 | 0.95915 | 0.96021 |
| T2 | CatBoost + `Flight Distance` as categorical | 0.96025 | 0.96014 | 0.96069 |
| T3 | + original-only teacher (`ogp_lgb`) | 0.96067 | 0.96043 | 0.96104 |
| In-house stack | T3 + LightGBM + XGBoost, fold-wise logit stack | **0.96076** | — | — |
| **G4** | + public OOF library (18 members) | **0.96218** | **0.96188** | **0.96238** |

Every accepted stage won **5/5 folds** against its predecessor. The private score is
higher than the public score, which is a good sign that the final stack was not tuned
to the public leaderboard.

> **Reproducibility note.** The core pipeline (T1–T3 + in-house stack) is fully
> self-contained. The last row, **G4**, uses a third-party public OOF library that is
> not bundled here; `stack --external-oof` can reproduce it if you download the
> library separately. See [docs/results.md](docs/results.md).

## Method

```mermaid
flowchart LR
    A[Competition train/test] --> V[Schema validation]
    O[Original Invistico survey] --> R[Smoothed target rates]
    O --> T[LightGBM teacher]
    V --> F[Feature builder]
    R --> F
    T --> F
    F --> L[LightGBM]
    F --> X[XGBoost]
    F --> C[CatBoost]
    L --> S[Fold-wise logistic stack]
    X --> S
    C --> S
    S --> P[Submission / API]
```

### The key idea

For a feature `c` and value `v`, the smoothed rate is

```text
             sum_{i in O, x_ic = v} y_i  +  alpha * y_bar_O
rate_c(v) = -------------------------------------------------
                  count_{i in O, x_ic = v}  +  alpha
```

with `alpha = 20`. The teacher is a LightGBM trained on the original data only
(800 trees, lr 0.03, 63 leaves; **0.99873 AUC on the original survey**). Its
competition-row probability is appended as `ogp_lgb`.

Why this is leakage-free:

1. Rates and teacher are fitted on **original labels only**.
2. Original rows are disjoint from competition rows.
3. Cross-validation splits only competition rows, so the features are constant with
   respect to the fold assignment.

### Validation gates

A candidate is accepted only if it improves OOF AUC **and** wins **at least 4/5
folds**. The research log also used a correlation gate (`corr < 0.995`) to reject
near-duplicates. This stopped several strong-but-redundant models (two-view head,
RealMLP, contrastive ranker) from reaching the submission. Details:
[docs/competition_journey.md](docs/competition_journey.md).

## Quickstart

```bash
git clone https://github.com/Fanwu-long/airline-satisfaction.git
cd airline-satisfaction

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev,api]"

# 1. Put your Kaggle token in ~/.kaggle/kaggle.json, accept the rules, then:
airline-satisfaction data --download
airline-satisfaction data                    # schema check

# 2. Fast end-to-end smoke test (~1 min, 20k rows, 2 folds)
airline-satisfaction train --smoke --model all
airline-satisfaction stack --artifacts artifacts_smoke

# 3. Full pipeline (LightGBM/XGBoost are fast; CatBoost is ~20-30 min on CPU)
airline-satisfaction train --model all
airline-satisfaction stack --max-corr 0.9995
airline-satisfaction export

# 4. Figures and notebook
airline-satisfaction figures
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

No data is committed. The downloader fetches:

* `playground-series-s6e10` — competition train/test;
* `teejmahal20/airline-passenger-satisfaction` — original survey.

## Project structure

```text
airline-satisfaction/
├── src/airline_satisfaction/
│   ├── config.py          # schema, constants, paths
│   ├── data.py            # validation, download, loaders
│   ├── features.py        # target rates, teacher, FeatureBuilder
│   ├── models.py          # LightGBM / XGBoost / CatBoost factories
│   ├── cv.py              # shared stratified folds
│   ├── metrics.py         # AUC, ECE, KS, bootstrap, lift
│   ├── train.py           # OOF training + artifacts
│   ├── stack.py           # fold-wise logit stacking + leakage guards
│   ├── predict.py         # inference from a model bundle
│   ├── deploy.py          # export artifacts/model
│   ├── plots.py           # EDA and model figures
│   └── cli.py             # airline-satisfaction <command>
├── api/                   # FastAPI service + tests
├── tests/                 # unit tests (20 tests)
├── notebooks/01_eda.ipynb # executed exploratory analysis
├── docs/                  # methodology, results, model card, data dictionary
├── scripts/               # notebook/results build helpers
├── reports/figures/       # generated figures used in this README
├── reports/results.json   # machine-readable metrics summary
├── Dockerfile
├── Makefile
└── .github/workflows/ci.yml
```

## API

The trained model bundle can be served with FastAPI:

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

Interactive docs: <http://127.0.0.1:8000/docs>. The service reads
`AIRLINE_MODEL_DIR` (default `artifacts/model`), so it works with any exported
bundle.

## Engineering notes

* **One feature path for training and inference** — `FeatureBuilder` is pickled into
  the model bundle, so the CLI/API cannot silently diverge from training.
* **Validated input** — schema, id uniqueness, rating ranges, and target encoding are
  checked before training.
* **Shared folds** — every model and the stacker use the same `folds.npy`; the
  external-stack path verifies `folds_seed42.npy` before fitting.
* **Honest metrics** — OOF AUC, log loss, Brier, ECE, KS, top-decile lift, and
  bootstrap confidence intervals are written to `artifacts/metrics`.
* **Tested** — 20 unit tests, Ruff lint/format, GitHub Actions CI on Python 3.10 and
  3.12.
* **Deployable** — CLI, FastAPI, Dockerfile, and an exported model bundle.

## What I learned

1. **External data is a feature-engineering problem, not a concatenation problem.**
   Row-level concatenation was weaker than rates + a teacher.
2. **Validate the stack, not just the model.** A 0.960 solo model can be worthless if
   it is 0.999 correlated with the incumbent.
3. **Gates beat vibes.** Fold-wise deltas and correlation checks prevented public-LB
   overfitting.
4. **Keep the last 0.003 honest.** The final gains are in the 4th–5th decimal place;
   reproducibility, not leaderboard chasing, is the deliverable.

## Documentation

| Document | Contents |
| --- | --- |
| [Methodology](docs/methodology.md) | Leakage-safe rates, teacher, models, stacking math |
| [Results](docs/results.md) | Leaderboard, ablation, rejected experiments |
| [Reproducing](docs/reproducing.md) | Commands, runtime, artifacts, optional G4 stack |
| [Model card](docs/model_card.md) | Intended use, limitations, ethics |
| [Data dictionary](docs/data_dictionary.md) | Columns, ranges, derived features |
| [Competition journey](docs/competition_journey.md) | Timeline, gates, lessons |
| [Notebook](notebooks/01_eda.ipynb) | Executed EDA with figures |

## Limitations

* The competition data is **synthetic**; the original survey is from a different
  airline population. Validate before any operational use.
* The model is trained for **ranking** (ROC AUC). Calibrate probabilities before
  treating them as absolute risk.
* The G4 score depends on a **third-party public OOF library**; the self-contained
  pipeline is slightly lower (0.96076 OOF).
* This is not a causal model: a higher rating is associated with satisfaction, not
  proven to cause it.

## Citation

```bibtex
@misc{long2026airline,
  title  = {Airline Satisfaction: a leakage-safe tabular pipeline for Kaggle Playground S6E10},
  author = {Long, Fanwu},
  year   = {2026},
  url    = {https://github.com/Fanwu-long/airline-satisfaction}
}
```

## License

Code: [MIT](LICENSE). Data: subject to the Kaggle competition and dataset terms; it is
not redistributed here.

---

<div align="center">
Built by <a href="https://github.com/Fanwu-long">Fanwu Long</a> · Kaggle
<a href="https://www.kaggle.com/fanwulong">fanwulong</a>
</div>
