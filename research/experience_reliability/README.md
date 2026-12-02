# Passenger experience reliability — research pilot

Local branch: research/experience-reliability-pilot. Not published to GitHub.
The legacy competition project is preserved; none of its fitted artifacts are reused.

## Start here

- [Pilot report (中文)](results/REPORT.zh-CN.md)
- [Predeclared protocol](PROTOCOL.md) and [configuration](pilot.json)
- [Aggregate results](results/comparison.csv) and [full aggregate metrics](results/metrics.json)
- [Post-hoc imputation diagnostic](POSTHOC_DIAGNOSTIC.md) and [diagnostic numbers](results/posthoc_median.json)
- [Observed environment](environment.txt)

The pilot compares CatBoost and ordinary TabM on a source-separated survey task with
held-out probability and conformal calibration. Three training seeds share a single
split; missingness is simulated. The target is neutral OR dissatisfied, not dissatisfaction
alone. No production/SOTA claim. The old competition teacher saw this survey's test labels;
its weights and features are not reused, and this study does not claim a historically unseen
external test set.

The main finding is pipeline sensitivity, not a neural-model win: changing CatBoost's handling
of missing ratings substantially closes the missingness gap. That diagnostic was post-hoc and
must not be promoted as confirmatory evidence.

No raw data, survey identifiers, or row-level predictions are included here. Data provenance,
license, and a truly independent validation source remain open before productisation.
