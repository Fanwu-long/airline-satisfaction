# Method comparison (P3)

Every method selects its own threshold with the Wilson-bound rule on the policy split; the
official 3,080-message test split is scored once.

| Method | Tau | Coverage | Accepted error | Upper bound | RC AUC |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR (3% target) | 0.930 | 71.01% | 1.23% | 1.79% | 0.0155 |
| TF-IDF + LR (5% target) | 0.780 | 83.08% | 2.62% | 3.31% | 0.0155 |
| TF-IDF + LR (10% target) | 0.345 | 97.86% | 8.73% | 9.79% | 0.0155 |
| TF-IDF, no temperature | 0.515 | 78.15% | 2.74% | 3.47% | 0.0184 |
| Naive Bayes + TF-IDF | 0.860 | 62.56% | 3.01% | 3.87% | 0.0425 |
| DistilBERT, seed 20260214 | 0.800 | 88.41% | 3.45% | 4.21% | 0.0153 |
| DistilBERT, seed 20260215 | 0.695 | 91.98% | 4.45% | 5.27% | 0.0161 |
| DistilBERT, seed 20260216 | 0.695 | 92.60% | 4.70% | 5.54% | 0.0168 |

## What the numbers say

- A stronger encoder raises coverage at the same target, but two of three DistilBERT seeds end
  above the 5% interval bound. The v2 rule is not seed-proof on this sample size.
- Temperature matters: without it the same target costs coverage (78.15% vs 83.08%) and a
  slightly worse upper bound.
- The target is a real dial: 3% costs 12 coverage points, 10% buys 15 more but accepts 8.73%.
- Naive Bayes is much weaker in coverage but its error stays bounded; its risk-coverage area is
  visibly worse, which is the expected direction.

![Risk-coverage under each method](../reports/figures/reviewflow/v2_model_comparison.png)

## Deviations from the protocol, reported as they are

- `bert-base-uncased` and `roberta-base` were **not run**. Their weights could not be
  downloaded within this session's bandwidth; the local cache held only `distilbert-base-uncased`
  and `microsoft/deberta-v3-small`.
- `microsoft/deberta-v3-small` could not be trained either: its sentencepiece tokenizer fails
  conversion in the installed transformers build (`AttributeError: 'NoneType' object has no
  attribute 'endswith'`), including with `use_fast=False`.
- To keep more than one non-neural family in the comparison, a multinomial Naive Bayes baseline
  was added. It is labelled as an addition, not a substitution.
- SelectiveNet is reported as `not_run` in the JSON; the local budget did not cover a joint
  rejection head.

Raw values including per-method curves: `research/reviewflow/exp_v2/method_comparison.json`.
