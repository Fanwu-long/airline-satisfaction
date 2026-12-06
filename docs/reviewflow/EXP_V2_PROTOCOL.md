# ReviewFlow extension protocol v2

This protocol extends `protocol-reviewflow-v1`. It does not change any v1 field, threshold,
split seed or published result. v1 files are read-only inputs:

| File | SHA256 |
|---|---|
| `research/reviewflow/benchmark_results.json` | `e391e1966b7c9d31475643b8d6d757112d212934b18b01b4b14841cb4673ebd3` |
| `research/reviewflow/benchmark_results_transformer.json` | `f0a8b7eaa75a11edfd8eded575ca422da7f1f75fce0589fe3c9bbc4938b56b53` |
| `docs/reviewflow/BENCHMARK_PROTOCOL.md` | `007773306ecfaabe78de531be5640cfa720d12bc9bdcaa5170322449db864007` |

Tags that must keep pointing at their current commits: `protocol-reviewflow-v1`
(`6dfde08e0c8481ae9994a10323c6a5574fc8b654`) and `pilot-protocol-v1`
(`9d96d8c165c763340eb7f24702f43d502acba270`).

## Endpoints

Primary (reported with 95% intervals):

1. Test-split accepted error at the 5% target under the v2 rule, including the Wilson upper bound.
2. Coverage at that rule.
3. Review-budget capture at 20% of the batch.

Secondary (descriptive, no multiplicity correction claimed):

- Split-seed and training-seed variation of threshold, coverage and capture.
- Margin and entropy queue orderings.
- Temperature on/off and 3%/5%/10% target sensitivity.
- A second intent dataset and a text-perturbation drift check.

Multiple comparisons: primary endpoints are two models × three metrics. Secondary comparisons
are descriptive and labelled as such; no corrected p-values are claimed.

## Splits and seeds

- Official test split stays fixed at 3,080 rows and is never resampled for model fitting.
- Split seeds: `20260214`, `20260215`, `20260216`, `20260217`, `20260218`. Only the
  fit/calibration/policy partition changes; test stays official.
- Training seeds for neural models: the same five values.
- Every result file records the seed, the v2 protocol body hash and a UTC timestamp.
- Seeds are reported in full. No seed is dropped after seeing results.

## Methods

- v1 rule (point estimate <= 5%): unchanged baseline.
- v2 rule (Wilson upper bound <= 5%): new `select_threshold_crc`; the v1 function is untouched.
- Queue orderings: confidence ascending (v1), margin ascending, entropy descending, random,
  confidence descending.
- Models: TF-IDF + logistic regression, DistilBERT, BERT-base, RoBERTa-base.
- SelectiveNet-style joint rejection head is reported only if it trains within the local budget;
  otherwise it is reported as not run.

## Reporting rules

Whatever direction the result takes is reported: a stronger encoder that does not change the
curve, an upper bound that still exceeds 5%, or a second dataset that disagrees with BANKING77
are all written as found. No post-hoc seed, method or metric selection.

## Outputs

- Results: `research/reviewflow/exp_v2/`.
- Figures: `reports/figures/reviewflow/v2_*`.
- Existing v1 figures and the README Results section are not modified; extensions are linked
  from an Extensions section.

## Covered scope

v1 listed "in-distribution only" as a limitation. v2 adds a second intent dataset (CLINC150)
and three input perturbations (typo, synonym, truncation). It still does not cover multilingual
text, out-of-scope rejection, or production traffic. Results are in
`research/reviewflow/exp_v2/EXTERNAL_REPORT.md`.

## Verification

`python scripts/verify_exp_v2.py` checks, in order: v1 file hashes, v2 protocol body hash,
seed list completeness, and internal consistency of every v2 result file.
