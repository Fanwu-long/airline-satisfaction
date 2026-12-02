# Reproducing the results

> **Historical competition-era documentation.** This page describes the retained legacy
> pipeline, not the independent reliability study. Its scores, target direction and
> provenance claims must not be transferred to the new study.
> See [research entry](../research/experience_reliability/README.md) and
> [legacy scope notes](legacy/INDEX.md).

## Requirements

* Python **3.10–3.12**
* 16 GB RAM (32 GB recommended for CatBoost on the full data)
* Optional NVIDIA GPU; the default configuration is CPU-only
* Kaggle account with the competition rules accepted

## 1. Install

```bash
git clone https://github.com/Fanwu-long/airline-satisfaction.git
cd airline-satisfaction
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev,api]"
```

## 2. Data

Put your Kaggle token at `~/.kaggle/kaggle.json` (or set
`KAGGLE_USERNAME`/`KAGGLE_KEY`), then:

```bash
airline-satisfaction data --download
airline-satisfaction data            # schema check
```

Expected files:

```text
data/raw/{train,test,sample_submission}.csv
data/original/{train,test}.csv
```

## 3. Quick check

```bash
airline-satisfaction train --smoke --model all
airline-satisfaction stack --artifacts artifacts_smoke
```

This runs on 20k rows with 2 folds and finishes in about a minute.

## 4. Full pipeline

```bash
# 5-fold LightGBM, XGBoost, CatBoost (the slow step is CatBoost)
airline-satisfaction train --model all

# fold-wise logistic stack of the three members
airline-satisfaction stack

# bundle the best model for inference / the API
airline-satisfaction export

# EDA + model figures
airline-satisfaction figures
```

Reference runtime on a 24-core Intel Ultra 9 275HX (CPU only):

| Step | Time |
| --- | ---: |
| Feature build (rates + teacher) | ~30 s |
| LightGBM, 5 folds + full refit | ~80 s |
| XGBoost, 5 folds + full refit | ~90 s |
| CatBoost, 5 folds + full refit | ~20–30 min |
| Stack | < 5 s |
| Figures | ~20 s |

For a faster CatBoost run, reduce `--catboost-iterations` (e.g. 400). Expect a
0.0002–0.0005 AUC drop.

## 5. Prediction

The repository ships `artifacts/model`, so this step does not require the training
data:

```bash
airline-satisfaction predict \
  --input examples/sample_passengers.csv \
  --output predictions.csv \
  --model-dir artifacts/model
```

To score the competition test set, use `--input data/raw/test.csv`.

## 6. API

```bash
uvicorn api.main:app --reload --port 8000
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @docs/example_passenger.json
```

Open <http://127.0.0.1:8000/docs> for the interactive schema.

## 7. Tests and lint

```bash
pytest -q
ruff check src tests api scripts
ruff format --check src tests api scripts
```

## 8. Reproducing the G4 competition stack (optional)

The final competition submission used a public OOF library that is not bundled.
Download it from Kaggle:

```text
dariushafshar/s6e10-golem-oof-library
```

Then:

```bash
airline-satisfaction train --model catboost   # creates the in-house member
airline-satisfaction stack \
  --external-oof /path/to/golem \
  --min-solo 0.955 \
  --max-corr 0.999
```

The stacker verifies the external fold file (`folds_seed42.npy`) and refuses to run
if the folds do not match, preventing accidental leakage.

## Artifacts

```text
artifacts/
├── feature_builder.joblib      # rates + teacher + feature config
├── folds.npy                   # shared 5-fold assignment
├── y.npy                       # training labels
├── test_ids.csv
├── oof/                        # *_oof.npy and *_test.npy per member
├── metrics/                    # per-model and stack JSON
├── models/                     # fitted pipelines / CatBoost .cbm
└── model/                      # deployment bundle (export)
```
