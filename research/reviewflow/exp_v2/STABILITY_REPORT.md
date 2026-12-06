# Stability and uncertainty (P2)

Three sources are reported separately. The official test split is never resampled for fitting;
only its rows are resampled for the finite-sample interval.

## Finite-sample uncertainty (bootstrap, B = 2000, fixed test split)

| Metric | Mean | 95% CI |
|---|---:|---|
| coverage | 0.8308 | 0.8175 – 0.8438 |
| accepted error | 0.0262 | 0.0203 – 0.0325 |
| Wilson upper bound | 0.0331 | 0.0266 – 0.0400 |
| capture @ 20% budget | 0.8365 | 0.7933 – 0.8782 |
| risk-coverage AUC | 0.0156 | 0.0123 – 0.0193 |

## Split randomness (5 partition seeds, TF-IDF)

| Metric | Mean | SD | Range |
|---|---:|---:|---|
| tau | 0.752 | 0.0407 | 0.680 – 0.780 |
| coverage | 0.8409 | 0.0157 | 0.8308 – 0.8685 |
| accepted error | 0.0309 | 0.0046 | 0.0262 – 0.0381 |
| capture @ 20% | 0.8271 | 0.0257 | 0.7848 – 0.8454 |
| risk-coverage AUC | 0.0158 | 0.0008 | 0.0151 – 0.0172 |

## Training randomness (5 training seeds, DistilBERT, Wilson-bound rule)

| Metric | Mean | SD | Range |
|---|---:|---:|---|
| tau | 0.726 | 0.0455 | 0.695 – 0.800 |
| coverage | 0.9097 | 0.0166 | 0.8841 – 0.9260 |
| accepted error | 0.0406 | 0.0053 | 0.0345 – 0.0470 |
| Wilson upper bound | 0.0486 | 0.0056 | 0.0421 – 0.0554 |
| capture @ 20% | 0.8252 | 0.0139 | 0.8068 – 0.8421 |

The threshold moves by about 0.05 across seeds in both families. Two of the five training seeds
end with a test upper bound above 5% (0.0527 and 0.0554), so the interval rule is stable in
direction but not guaranteed seed by seed. This is reported as found rather than dropped.

![Threshold and interval stability](../reports/figures/reviewflow/v2_stability.png)

Raw values: `research/reviewflow/exp_v2/stability.json`.
