# Methodology

## 1. Problem framing

Kaggle Playground **S6E10** asks for the probability that an airline passenger is
satisfied, evaluated by **ROC AUC**. The data is synthetic and derived from the
public **Invistico Airlines** survey, which is also available on Kaggle. This gives a
rare opportunity: an independent labelled sample from the same domain.

The modelling question is therefore not only "which classifier fits the synthetic
table?" but "how can the original labelled sample be used **without leaking the
competition target**?"

## 2. Leakage-safe external signal

### 2.1 Per-value target rates

For every feature `c` and value `v`, fit on the original dataset `O`:

```text
             sum_{i in O, x_ic = v} y_i  +  alpha * y_bar_O
rate_c(v) = -------------------------------------------------
                  count_{i in O, x_ic = v}  +  alpha
```

with smoothing `alpha = 20` and `y_bar_O = 0.43446`. The transform is applied to
all 21 raw features plus the segment `Type of Travel | Class | Customer Type`
(22 encoded columns). Unseen values map to `NaN`, which the tree models handle.

Why this is safe:

* rates are computed from **original labels only**;
* the original rows are disjoint from the competition rows;
* cross-validation only splits the competition rows, and the rates do not depend on
  the fold assignment or on any competition label.

This single change lifted the LightGBM baseline from **0.95869** to **0.95967** OOF.

### 2.2 Original-only teacher (ogp_lgb)

A LightGBM teacher is trained on the original dataset (800 trees, learning rate 0.03,
63 leaves, depth-unbounded) and its predicted probability is appended as a feature
for the competition rows. The teacher reaches **0.99873 AUC on the original data**;
its competition-row predictions are a compact, non-linear summary of the original
decision boundary. Adding `ogp_lgb` to CatBoost lifted OOF from **0.96025** to
**0.96067**.

The teacher never sees a competition label, so it cannot memorise the validation
folds. The only risk is distribution shift between the original and synthetic data,
which is measured by the fold-wise gains below.

## 3. Models

| Model | Features | Handling | OOF AUC |
| --- | --- | --- | --- |
| LightGBM baseline | raw 21 | median/most-frequent + one-hot | 0.95869 |
| LightGBM + rates | raw + 22 rates | same | 0.95967 |
| CatBoost + rates | raw + 22 rates | native categoricals, `Flight Distance` as categorical | 0.96025 |
| CatBoost + rates + teacher | + `ogp_lgb` | same | **0.96067** |
| LightGBM / XGBoost + rates + teacher | + `ogp_lgb` | one-hot | ~0.9597–0.9600 |
| OOF stack | logits of all members | fold-wise logistic regression | ~0.961 |

CatBoost treats **Flight Distance** as a categorical feature because the synthetic
generator repeats a small set of distances; this was worth about **+0.0006 AUC** over
the LightGBM version.

## 4. Validation protocol

* 5-fold **stratified** K-fold, `shuffle=True`, `random_state=42`.
* The same fold assignment is used by every model and by the stacker.
* Metrics: ROC AUC (primary), log loss, Brier score, ECE, KS, top-decile lift,
  bootstrap 95% confidence interval.
* A candidate is accepted only if it improves OOF AUC **and** wins at least 4/5 folds.
  The research log also used a correlation gate (`corr < 0.995`) to reject models
  that were near-duplicates of the incumbent.
* The stack is fitted **fold-wise**: for each validation fold, the meta-model is
  trained on the other folds' OOF predictions. A final meta-model is refit on all OOF
  rows for the test prediction.

## 5. Stacking and the competition submission

The reproducible stack combines the in-house LightGBM, XGBoost, and CatBoost members
on the logit scale. The **competition submission** went one step further and added a
public OOF library (18 diverse members, including TabPFN, RealMLP, CatBoost-CTR, and a
247-model public stack). The same fold seed was verified before stacking
(`fold_match = 1.0`), and members were filtered by solo AUC and correlation.

That final stack, **G4**, reached **0.96218 OOF**, **0.96188 public LB**, and
**0.96238 private LB** — rank **164 / 3,734** (top 4.4%).

The external library is **not bundled** in this repository: it is several hundred MB,
belongs to other Kaggle users, and is not needed for the core pipeline. The optional
`stack --external-oof` command documents how to reproduce G4 if the library is
downloaded separately.

## 6. Why the scores are close

The synthetic dataset is large and the raw features already explain most of the
signal. The last 0.003 AUC is hard-won: each accepted change is in the 4th–5th decimal
place. This is why the project uses fold-wise gates, confidence intervals, and
correlation checks instead of chasing single-fold improvements.

## 7. Reproducibility notes

* All random seeds are fixed to 42.
* CatBoost is trained on CPU by default for portability; GPU training is available by
  changing `task_type` in `models.py`.
* Exact bit-for-bit reproducibility is not guaranteed across BLAS/CPU/GPU versions.
  Expected variation is around **±0.0002** AUC for CatBoost.
* Reference metrics are committed in `reports/results.json`. Prediction arrays are
  not committed because they are large binaries; run
  `airline-satisfaction train --model catboost` to regenerate them.
