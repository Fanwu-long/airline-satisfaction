# CRC threshold extension (P1)

Rule under test: keep the accepted-error Wilson 95% upper bound at or below 5%, then take the
largest coverage; ties go to the higher threshold. The v1 rule keeps only the point estimate
under 5%. Both are selected on the policy split; the official test split is scored once.

| Model | v1 tau | v1 test coverage | v1 test upper | v2 tau | v2 test coverage | v2 test upper | coverage cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | 0.685 | 87.05% | 5.00% | 0.78 | 83.08% | 3.31% | 3.97 pp |
| DistilBERT | 0.67 | 92.24% | 5.52% | 0.80 | 88.41% | 4.21% | 3.83 pp |

Both v2 operating points satisfy the interval bound. The price is roughly four coverage
points: about 120 messages per 3,080 that must now be reviewed rather than sent automatically.
The v1 numbers are unchanged; this file only adds the interval-based variant.

![Risk-coverage curves with both operating points](../reports/figures/reviewflow/v2_crc_comparison.png)

Raw values, seeds and provenance: `research/reviewflow/exp_v2/crc_threshold.json`.

Reproduce: `python scripts/exp_v2_crc.py` then `python scripts/build_exp_v2_crc_figure.py`.
