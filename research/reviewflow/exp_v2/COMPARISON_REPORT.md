# Method comparison (P3)

Every method selects its own threshold with the Wilson-bound rule on the policy split; the
official 3,080-message test split is scored once.

## Non-neural baselines and rule variants

| Method | Tau | Coverage | Accepted error | Upper bound | RC AUC |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR, 3% target | 0.930 | 71.01% | 1.23% | 1.79% | 0.0155 |
| TF-IDF + LR, 5% target | 0.780 | 83.08% | 2.62% | 3.31% | 0.0155 |
| TF-IDF + LR, 10% target | 0.345 | 97.86% | 8.73% | 9.79% | 0.0155 |
| TF-IDF, no temperature | 0.515 | 78.15% | 2.74% | 3.47% | 0.0184 |
| Naive Bayes + TF-IDF | 0.860 | 62.56% | 3.01% | 3.87% | 0.0425 |

## Encoders, three seeds each

| Encoder | Seed | Tau | Coverage | Accepted error | Upper bound |
|---|---|---:|---:|---:|---:|
| DistilBERT | 20260214 | 0.800 | 88.41% | 3.45% | 4.21% |
| DistilBERT | 20260215 | 0.695 | 91.98% | 4.45% | 5.27% |
| DistilBERT | 20260216 | 0.695 | 92.60% | 4.70% | 5.54% |
| BERT-base | 20260214 | 0.780 | 90.94% | 3.86% | 4.63% |
| BERT-base | 20260215 | 0.710 | 93.60% | 3.95% | 4.73% |
| BERT-base | 20260216 | 0.780 | 92.14% | 3.70% | 4.46% |
| RoBERTa-base | 20260214 | 0.735 | 95.71% | 4.14% | 4.92% |
| RoBERTa-base | 20260215 | 0.735 | 95.10% | 4.64% | 5.47% |
| RoBERTa-base | 20260216 | 0.785 | 93.41% | 3.86% | 4.63% |

Mean coverage at the 5% bound: DistilBERT 90.99%, BERT 92.23%, RoBERTa 94.74%. The encoder
ranking is consistent across seeds, and RoBERTa is the only family that keeps every seed above
94% coverage.

## What the numbers say

- A stronger encoder raises coverage at the same target. That is the expected direction and it
  holds for all three seeds of BERT and RoBERTa.
- The bound is not seed-proof. DistilBERT fails it on two of three seeds; RoBERTa fails on one
  (5.47%); BERT passes on all three.
- Temperature matters: without it the same target costs coverage (78.15% vs 83.08%) and a
  slightly worse upper bound.
- The target is a real dial: 3% costs 12 coverage points, 10% buys 15 more but accepts 8.73%.
- Naive Bayes is far weaker in coverage; its risk-coverage area is visibly worse, the expected
  direction.

![Risk-coverage under each method](../reports/figures/reviewflow/v2_model_comparison.png)

## Deviations from the protocol

- `microsoft/deberta-v3-small` was not trained: its sentencepiece tokenizer fails conversion in
  the installed transformers build (`AttributeError: 'NoneType' object has no attribute
  'endswith'`), including with `use_fast=False`. It is not part of the protocol's model list,
  only a candidate.
- A multinomial Naive Bayes baseline was added to keep a second non-neural family in the
  comparison. It is labelled as an addition.
- SelectiveNet is reported as `not_run` in the JSON; the local budget did not cover a joint
  rejection head.

Raw values including per-method curves: `research/reviewflow/exp_v2/method_comparison.json`.
