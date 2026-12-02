# Command line

> **Historical competition-era documentation.** This page describes the retained legacy
> pipeline, not the independent reliability study. Its scores, target direction and
> provenance claims must not be transferred to the new study.
> See [research entry](../research/experience_reliability/README.md) and
> [legacy scope notes](legacy/INDEX.md).

Install the package in editable mode:

```bash
pip install -e ".[dev,api]"
```

After activation, `airline-satisfaction` is on PATH. You can also run
`python -m airline_satisfaction`.

## Commands

| Command | Purpose |
| --- | --- |
| `data` | Validate the local files, or download them from Kaggle with `--download` |
| `train` | Train one or all models with 5-fold OOF predictions |
| `stack` | Fit the fold-wise logistic stack |
| `export` | Copy the best model and feature builder into `artifacts/model` |
| `predict` | Score a CSV file |
| `figures` | Regenerate EDA and model figures |

## Common options

| Option | Default | Applies to |
| --- | --- | --- |
| `--data-dir` | `data` | data, train, stack, figures |
| `--artifacts` | `artifacts` | train, stack, export |
| `--seed` | 42 | train, stack |
| `--folds` | 5 | train, stack |
| `--threads` | -1 (all cores) | train |

## Training

```bash
# quick end-to-end check: 20k rows, 2 folds, 80 trees
airline-satisfaction train --smoke --model all --artifacts artifacts_smoke
airline-satisfaction stack --artifacts artifacts_smoke

# full run
airline-satisfaction train --model all
airline-satisfaction stack --max-corr 0.9995
airline-satisfaction export
```

`--model` accepts `lgbm`, `catboost`, `xgb`, or `all`. Use `--no-original` to
disable the external-data features, and `--extended` to add the optional aggregate
features.

## Prediction

```bash
airline-satisfaction predict \
  --input examples/sample_passengers.csv \
  --output reports/predictions/examples.csv \
  --model-dir artifacts/model
```

Output columns:

| Column | Meaning |
| --- | --- |
| `id` | Input id, or a row number when the input has no `id` |
| `satisfaction` | Predicted probability of being satisfied |
| `prediction` | 1 when the probability is at least `--threshold` (default 0.5) |

## Figures

```bash
airline-satisfaction figures --out reports/figures
```

The command writes the banner, pipeline diagram, EDA panels, model comparison, feature
importance, ROC/calibration, and lift figures.
