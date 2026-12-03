# Model card

> **Historical competition-era documentation.** This page describes the retained legacy
> pipeline, not the independent reliability study. Its scores, target direction and
> provenance claims must not be transferred to the new study.
> See [research entry](../research/experience_reliability/README.md) and
> [legacy scope notes](legacy/INDEX.md).

## Model

CatBoost on leakage-safe original-data features, optionally stacked with LightGBM,
XGBoost, and a public OOF library.

| Field | Value |
| --- | --- |
| Task | Binary classification / probability ranking |
| Target | `satisfaction` (1 = satisfied) |
| Metric | ROC AUC |
| Version | 1.0.0 |
| Code license | MIT |
| Data | Kaggle competition and dataset terms |

## Intended use

* Research and benchmarking on tabular airline satisfaction data.
* Reference implementation of external-data target encoding and fold-wise stacking.
* Demo inference through the CLI, Python API, or FastAPI service.

## Out of scope

* Operational airline decisions without recalibration and a fairness review.
* Causal claims about service changes.
* Individual-level decisions with legal or financial consequences.
* A different airline, route network, or survey instrument without retraining.

## Training data

| Source | Rows | Role |
| --- | ---: | --- |
| Competition train | 699,635 | Fitting and 5-fold validation |
| Original Invistico survey | 129,880 | Target rates and teacher |

External features use only original labels. Competition labels are never used to fit
the rates or the teacher.

## Metrics

| Metric | Value |
| --- | ---: |
| OOF ROC AUC (T3) | 0.96067 |
| OOF ROC AUC (G4) | 0.96218 |
| Public LB ROC AUC | 0.96188 |
| Private LB ROC AUC | 0.96238 |
| Log loss (T3 OOF) | 0.2233 |
| Brier (T3 OOF) | 0.0597 |
| ECE (stack OOF) | 0.0010 |

## Limitations

* The competition data is synthetic; the original survey is from a different
  population.
* Satisfaction is self-reported and may contain response bias.
* Fare, route, aircraft type, seasonality, and loyalty tier are not available.
* The model is trained for ranking. Calibrate probabilities before treating them as
  absolute risk.
* The G4 score depends on a third-party public OOF library; the self-contained stack
  reaches 0.96076 OOF.

## Ethical considerations

Passenger data can be sensitive even when the prediction task is low-stakes. Do not
join the model to personally identifiable information, do not use it to deny service,
and audit group-level error rates before deployment.

## Citation

```bibtex
@misc{long2026airline,
  title  = {Airline Satisfaction: a leakage-safe tabular pipeline for Kaggle Playground S6E10},
  author = {Long, Fanwu},
  year   = {2026},
  url    = {https://github.com/Fanwu-long/airline-satisfaction}
}
```
