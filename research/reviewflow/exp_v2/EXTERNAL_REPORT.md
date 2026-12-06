# External validity and drift (P4)

Second dataset: CLINC150 in-scope intents (150 labels, 15,000 train / 4,500 test), pinned at
SHA256 `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`.
Same split rule, same temperature fit, same Wilson-bound threshold rule.

| Dataset | tau | coverage | accepted error | Wilson upper | ECE | capture @20% | lift vs random |
|---|---:|---:|---:|---:|---:|---:|---:|
| BANKING77 | 0.78 | 83.08% | 2.62% | 3.31% | 0.0072 | 83.99% | 4.20x |
| CLINC150 | 0.52 | 94.96% | 5.92% | 6.67% | 0.0187 | 83.64% | 4.18x |

Two findings, both reported as found:

1. Queue concentration reproduces: the lowest-confidence 20% still covers about 84% of model
   errors on a different intent taxonomy, so the ordering effect is not a BANKING77 accident.
2. The 5% interval bound does not transfer. On CLINC150 the policy split accepted the rule but
   the official test upper bound is 6.67%, above target. A threshold calibrated on one split of
   one dataset does not carry its bound to another dataset.

## Perturbation drift on the BANKING77 test split

Threshold fixed at the v2 value (0.78); only the input text changes.

| Perturbation | coverage | accepted error | ECE | capture @20% |
|---|---:|---:|---:|---:|
| typo (one adjacent swap) | 77.50% | 3.39% | 0.0092 | 74.19% |
| synonym substitution | 77.79% | 5.47% | 0.0220 | 67.48% |
| truncate to half length | 34.71% | 28.81% | 0.2250 | 29.37% |

Truncation is catastrophic for both coverage and calibration; synonyms matter more for error
than for coverage; a single typo is mild. The v2 protocol therefore treats
"in-distribution only" as partially addressed: two datasets and three perturbations are
covered, and nothing more is claimed.

Raw values: `research/reviewflow/exp_v2/external.json`.
