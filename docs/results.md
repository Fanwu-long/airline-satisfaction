# Results

> **Historical competition-era documentation.** This page describes the retained legacy
> pipeline, not the independent reliability study. Its scores, target direction and
> provenance claims must not be transferred to the new study.
> See [research entry](../research/experience_reliability/README.md) and
> [legacy scope notes](legacy/INDEX.md).

## Leaderboard

| Metric | Score |
| --- | ---: |
| Public LB ROC AUC | **0.96188** |
| Private LB ROC AUC | **0.96238** |
| Rank | **164 / 3,734** |
| Best OOF ROC AUC | **0.96218** |

The private score is higher than the public score, which is consistent with a stack
that was not selected against the public split.

## OOF ablation

| Stage | Change | OOF AUC | Delta | Public LB | Private LB |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline | LightGBM, raw features | 0.95869 | — | 0.95802 | 0.95927 |
| T1 | + original-data target rates | 0.95967 | +0.00098 | 0.95915 | 0.96021 |
| T2 | CatBoost + `Flight Distance` categorical | 0.96025 | +0.00059 | 0.96014 | 0.96069 |
| T3 | + original-only teacher | 0.96067 | +0.00042 | 0.96043 | 0.96104 |
| In-house stack | T3 + LightGBM + XGBoost | **0.96076** | +0.00009 | — | — |
| G4 | + public OOF library | **0.96218** | +0.00151 | **0.96188** | **0.96238** |

Each accepted single-model stage won five of five folds against its predecessor.

## T3 fold results

| Fold | AUC |
| --- | ---: |
| 1 | 0.960685 |
| 2 | 0.959672 |
| 3 | 0.961349 |
| 4 | 0.960974 |
| 5 | 0.960708 |
| Mean | 0.960678 |
| Standard deviation | 0.00056 |

## Reproducibility check

The package was rerun on the full data and compared with the retained T3 reference:

| Check | Result |
| --- | --- |
| T3 OOF AUC | 0.960671 (reference 0.960671) |
| T3 fold AUCs | identical to six decimals |
| T3 test predictions vs reference submission | Pearson 1.000000, max abs diff 1.1e-16 |

## Feature importance

![CatBoost feature importance](../reports/figures/07_feature_importance.png)

`ogp_lgb` is the most important single feature, followed by `Flight Distance`, its
original-data rate, and the service ratings. Removing the teacher costs about 0.0004
AUC; the raw ratings and segment features remain in use.

## Calibration and ranking

![ROC and calibration](../reports/figures/08_roc_calibration.png)

The stack has an OOF ECE of approximately 0.001 and a top-decile satisfaction lift of
2.20×. These are ranking diagnostics, not evidence that the probabilities are
operational risk estimates.

## Rejected experiments

| Experiment | Idea | OOF AUC | Reason |
| --- | --- | ---: | --- |
| K2 micro-features | hand-crafted interactions | ~0.9587 | no stable gain over baseline |
| K3-F1 Two-View | service/view disagreement head | 0.95522 | −8.6e-6 vs G4, 1/5 folds |
| K3-F2 Contra Ranker | contrastive ranking auxiliary task | 0.60589 | negative stack delta |
| K3-F2b Sure Gate | gate F2 by G4 confidence | — | −0.00142, 0/5 folds |
| K3-F3 RealMLP | GPU MLP on rates + teacher | 0.95910 | correlation 0.99648 with T3 |
| K3-E2b TFM pack | add used TFM OOF | 0.96216 | −2.7e-5, 1/5 folds |

## Observations

* The original survey is the largest source of gain, but only when the encoding is
  fitted outside the competition folds.
* A learned teacher (0.99873 AUC on the original data) is a more compact feature than
  a large set of hand-built interactions.
* CatBoost's categorical handling of repeated flight distances adds about 0.0006 AUC
  over the one-hot LightGBM version.
* Most of the remaining gain comes from combining models with different inductive
  biases. Several individually strong models added nothing because they were highly
  correlated with the incumbent.
