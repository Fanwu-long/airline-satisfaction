# Post-hoc missingness diagnostic (not part of the frozen primary experiment)

The first pilot showed a large missingness gap. It also compared different preprocessing:
CatBoost native NaN routing and TabM train-median imputation. Do not interpret the primary
result as a causal architecture comparison.

This diagnostic was specified **after** seeing the primary test results. It uses only seed 42,
retrains CatBoost with exactly the frozen configuration and source partitions, and compares:

1. Native NaN handling (replication of the primary run).
2. Fill missing service-rating cells with medians fitted solely on the model-fit partition.

Do not retune model hyperparameters, probabilities, confidence thresholds, or conformal quantiles
against the stress test. Keep primary probability/calibration choices. This diagnoses a pipeline
mechanism; it is not a new held-out model-selection experiment and is not used to pick a final
production system. Report all stress scenarios, including negative outcomes. A future controlled
imputation/training-mask study requires a new predeclared evaluation.
