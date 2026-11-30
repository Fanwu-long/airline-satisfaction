# Model card

## Model

**Airline satisfaction ensemble** — CatBoost on leakage-safe original-data features,
optionally stacked with LightGBM/XGBoost and a public OOF library.

* Task: binary classification / probability ranking
* Target: passenger satisfaction (`satisfied` = 1)
* Metric: ROC AUC
* Version: 1.0.0
* License: MIT (code); data remains subject to Kaggle terms

## Intended use

* Educational and research use on tabular airline satisfaction data.
* Benchmarking leakage-safe external-data feature engineering.
* A reference implementation of fold-wise stacking and validation gates.
* Demo inference through the CLI or FastAPI service.

## Out-of-scope use

* Real airline operational decisions without recalibration and a fairness audit.
* Causal claims about service changes ("raising wifi by one point increases
  satisfaction by X").
* Individual-level decisions with legal or financial consequences.
* Applying the model to a different airline, route network, or survey instrument
  without retraining.

## Training data

* **Competition**: 699,635 synthetic passenger rows (Kaggle Playground S6E10).
* **Original**: 129,880 Invistico Airlines survey rows, used only for target-rate
  features and the teacher. No competition labels are used to fit external features.
* Validation: 5-fold stratified CV, seed 42, shared folds across all models.

## Metrics

| Metric | Value |
| --- | ---: |
| OOF ROC AUC (T3, 5-fold) | 0.96067 |
| OOF ROC AUC (G4 stack) | 0.96218 |
| Public LB ROC AUC | 0.96188 |
| Private LB ROC AUC | 0.96238 |
| Log loss (T3 OOF) | 0.2233 |
| Brier (T3 OOF) | 0.0597 |
| ECE (stack OOF) | 0.0010 |

Exact values are in `artifacts/metrics/*.json` after training.

## Limitations

* **Synthetic shift.** The competition data is generated from the original survey;
  the relationship may not hold for a new airline or a new survey wave.
* **Survey self-report.** Satisfaction is self-reported and may encode response bias.
* **Unobserved variables.** Fare, route, aircraft type, seasonality, and loyalty tier
  are not available.
* **Calibration.** The model is trained for ranking; use calibration (isotonic or
  Platt) before treating probabilities as absolute risk.
* **External OOF stack.** The G4 score depends on a third-party public OOF library;
  the self-contained pipeline is slightly lower.

## Ethical considerations

Satisfaction prediction is low-stakes compared with credit or hiring, but passenger
data can still be sensitive. Do not join this model to personally identifiable
information, do not use it to deny service, and audit group-level error rates before
any operational deployment.

## Citation

```bibtex
@misc{long2026airline,
  title  = {Airline Satisfaction: a leakage-safe tabular pipeline for Kaggle Playground S6E10},
  author = {Long, Fanwu},
  year   = {2026},
  url    = {https://github.com/Fanwu-long/airline-satisfaction}
}
```
