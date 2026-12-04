# Methodology

> **Historical competition-era documentation.** This page describes the retained legacy
> pipeline, not the independent reliability study. Its scores, target direction and
> provenance claims must not be transferred to the new study.
> See [research entry](../research/experience_reliability/README.md) and
> [legacy scope notes](legacy/INDEX.md).

## Data

| Source | Rows | Use |
| --- | ---: | --- |
| Competition train | 699,635 | Model fitting and 5-fold validation |
| Competition test | 299,844 | Prediction |
| Original Invistico survey | 129,880 | Target rates and the teacher only |

The competition target is `satisfaction` (44.36% positive). The original survey has
a 43.45% positive rate.

## External signal

The original survey is an independent labelled sample from the same domain. It is
used in two ways.

### Smoothed target rates

For each feature `c` and value `v`:

```text
             sum_{i in O, x_ic = v} y_i  +  alpha * y_bar_O
rate_c(v) = -------------------------------------------------
                  count_{i in O, x_ic = v}  +  alpha
```

with `alpha = 20` and `y_bar_O = 0.43446`. The transform covers all 21 features plus
the segment `Type of Travel | Class | Customer Type`, producing 22 columns. Values
not present in the original data become `NaN`, which the tree models handle.

### Original-only teacher

A LightGBM teacher is fitted on the original survey (800 trees, learning rate 0.03,
63 leaves). Its predicted probability on each competition row is added as
`ogp_lgb`. The teacher reaches 0.99873 AUC on the original data.

### Leakage control

* Rates and teacher use original labels only.
* Original rows are disjoint from competition rows.
* Cross-validation splits only competition rows; the external features do not depend
  on the fold assignment or on any competition label.

The rates improve the raw LightGBM baseline from 0.95869 to 0.95967 OOF AUC. The
teacher adds 0.00042 on top of the CatBoost + rates model.

## Models

| Model | Features | Categorical handling | OOF AUC |
| --- | --- | --- | ---: |
| LightGBM baseline | raw 21 | one-hot | 0.95869 |
| LightGBM + rates | raw + 22 rates | one-hot | 0.95967 |
| CatBoost + rates | raw + 22 rates | native; `Flight Distance` as categorical | 0.96025 |
| CatBoost + rates + teacher | + `ogp_lgb` | native | **0.96067** |
| LightGBM / XGBoost + rates + teacher | + `ogp_lgb` | one-hot | 0.95979 / 0.95993 |
| Fold-wise logistic stack | logits of the three models | — | **0.96076** |

`Flight Distance` is treated as categorical only for CatBoost because the synthetic
generator repeats a small set of distances. This is worth about +0.0006 AUC over the
one-hot version.

## Validation

* 5-fold stratified K-fold, `shuffle=True`, `random_state=42`.
* Every model and the stacker use the same fold assignment.
* Primary metric: ROC AUC. Log loss, Brier score, ECE, KS, top-decile lift, and a
  bootstrap confidence interval are also recorded.
* A candidate is accepted only if it improves OOF AUC and wins at least four of five
  folds. The research log also used a correlation gate (`corr < 0.995`) to reject
  models that were too close to the incumbent.
* The stack is fitted fold-wise: for each validation fold, the meta-model is trained
  on the other folds' OOF predictions. A final meta-model is refit on all OOF rows for
  the test prediction.

## Competition stack

The reproducible stack uses the three in-house models. The final competition
submission, G4, added an 18-member public OOF library; the fold seed was verified
(`fold_match = 1.0`) and members were filtered by solo AUC and correlation. G4
reached 0.96218 OOF, 0.96188 public, and 0.96238 private.

The library is not bundled: it is large, belongs to other Kaggle users, and is not
required for the core pipeline. `stack --external-oof` reproduces the procedure when
the library is present.

## Reproducibility

* Seeds are fixed to 42.
* CatBoost runs on CPU by default. Change `task_type` in `models.py` for GPU.
* Exact equality across BLAS/CPU/GPU versions is not guaranteed. CatBoost variation is
  typically within ±0.0002 AUC.
* Prediction arrays are not committed. Run `train --model catboost` to regenerate
  them; the archived competition snapshot is `docs/legacy/v1_leaderboard_snapshot.json`.
