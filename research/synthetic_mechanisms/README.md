# Explicitly synthetic mechanism track

This track generates fictional questionnaire records from an explicit mathematical mechanism documented in this repository.
It does not use SFO or Kaggle observations, fit a generator to real passengers, obtain LLM
labels, or claim external validation. The actual official survey is a separate
[SFO annual transfer study](../sfo_transfer/README.md).

## What exists locally

The reproducible suite contains **9,500 unique fictional records**, exported as **18,500 CSV rows**
because the two test cohorts each have four paired missingness versions:

| Partition | Unique records | Versions |
|---|---:|---|
| Training | 5,000 | Complete, reference mechanism |
| Validation | 1,500 | Complete, reference mechanism |
| Reference test | 1,500 | None, MCAR, MAR, MNAR |
| Shifted test | 1,500 | None, MCAR, MAR, MNAR |

The paired versions are not independent samples. Their complete covariates and labels are
identical within regime. Data-generation seeds differ across train/validation/test cohorts;
model seeds must not determine feature missingness. [Manifest](suite_manifest.json) records
seeds, hashes, realised missing rates, and which inputs are allowed.

## Mechanism

1. Generate simplified age, flight, delay, categorical and latent service-quality factors.
2. Convert service scores to ordinal1..5 through explicit thresholds; independently generate
   a not-applicable0 state. No parameter is estimated from real respondents.
3. Generate a logistic low-satisfaction probability from complete ratings, visible covariates
   and a realised latent noise term; draw a binary label using an independent random stream.
4. Only afterwards impose missingness on service-rating cells.

MCAR uses a constant Bernoulli missing probability. MAR uses retained visible covariates
(age/travel/customer/distance/delay). MNAR depends on the score that will be hidden, never
the label. For MAR/MNAR an intercept matches the requested expected rate on the synthetic
cohort; observed realised missingness can differ. Shifted changes mix, delays, service
relationships and the label mechanism; it is not a claim about a real airline.

The generator includes an oracle field named true_probability conditional on realised
latent noise, plus synthetic_id/origin/is_synthetic. **None is a model input.** Only the
22 explicit feature_columns may be used, excluding target and all audit/provenance fields.
The oracle is not a missing label to be fed back into training, nor a Bayes posterior given
incomplete observed features. Every manifest lists these exclusions.

## Recreate / customise

```bash
python -m airline_satisfaction.research.cli synthetic-suite --out artifacts/my_synthetic_suite
python -m airline_satisfaction.research.synthetic --rows 5000 --seed 42 --regime shifted --missingness MNAR --rate 0.3 --out artifacts/my_shifted_mnar
```

Existing output directories are refused. Raw synthetic CSVs go to ignored artifacts by
default; choose ignored paths when customising. The single-dataset CLI writes write.csv
and manifest.json. Keep those files together. The complete coefficient/threshold formulas
are recorded in the per-dataset manifest and [generator source](../../src/airline_satisfaction/research/synthetic.py).

Use it for known-mechanism unit/stress experiments. Do not mix it into the official2017
holdout, describe it as 18,500 observed passengers, or claim it proves real nonresponse
robustness. A real-data-fitted generator would be a different, presently unimplemented study.
