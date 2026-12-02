# Controlled missingness study — protocol v2

Frozen before inspecting the v2 holdout metrics. This is a follow-up to the exploratory
pilot and its explicitly post-hoc imputation diagnostic; neither is erased or relabelled.

## Question

Does training with missing service ratings help once both models receive the same
training-only imputation and missingness indicators? Does an explicit, observable input
quality rule improve the error/review trade-off compared with confidence alone?

This is not a proposed new learning algorithm. The potential contribution is a reproducible
failure analysis and evidence-based decision interface for incomplete experience surveys.
If the overall survey answer is known, read it instead of predicting it.

## Data partition

Reconstruct the pilot's 20,000 training / 4,000 tuning / 4,000 probability-calibration /
4,000 conformal-calibration records with its original split seed. From the remaining
71,904 source-train records, take exactly 20,000 stratified holdout records using seed
20261203. Do not evaluate the previously used source-test file in this round.

Verify hashes and disjoint ids/exact predictor records. Every arm and seed uses the same
holdout. Do not select a winning seed. The new holdout was not used by the independent
pilot, but shares its source and was historically used by a legacy competition teacher.
That teacher is never loaded. This is **not** new external, temporal, cross-airline or
historically unexposed validation. Collection provenance and license remain unresolved.

## Four arms, three training seeds

| Arm | Model | Preprocessing | Training views |
| --- | --- | --- | --- |
| catboost_plain | CatBoost | shared median + 14 missing indicators | two copies of clean train |
| catboost_augmented | CatBoost | same | clean + one 15% MCAR-masked copy |
| tabm_plain | small ordinary TabM | same, then its train-only scaling | two copies of clean train |
| tabm_augmented | small ordinary TabM | same, then its train-only scaling | clean + one 15% MCAR-masked copy |

All numeric medians are fitted on the original 20,000 model-fit records, before masking.
Missingness indicators are derived from raw NaNs; rating zero is not missing. Category
handling remains model-specific and is documented, so this is still not pure architecture
causality. Flight Distance stays numeric. No teacher, original-label target-rate encoding,
competition data, pretrained models, or public OOF.

Plain and augmented arms both see 40,000 training rows. The augmentation mask is the same
for both models and all model seeds (mask seed 20261204). This controls record count and
mask realisation, not effective information or identical optimisation trajectories.
The three seeds 42/43/44 represent optimisation variability, not independent datasets.

Hyperparameters stay at the pilot's predeclared values: CatBoost CPU depth6, max600;
TabM GPU ordinary (not TabM-dagger) k8, width128, max40 epochs. Early stopping uses clean
tuning NLL. No sweep, test-driven threshold changes, or post-hoc best-arm deployment.

## Calibration and pressure tests

Probability calibrators fit only probability-calibration labels; choose among identity,
temperature, sigmoid, isotonic by clean tuning NLL. Conformal quantiles fit only their own
4,000 labels. Keep calibration clean-only even for augmented models: test whether its
reliability extends, do not imply it does.

Prespecified tests: clean, 10% and 30% MCAR rating removal, and wifi/online-booking/
online-boarding answers simultaneously unavailable. Masks use seed20261205, identical
across arms and model seeds. These are simulations, not observed nonresponse mechanisms.
We expect shift to violate conformal exchangeability; report empirical coverage and set
sizes, never blanket conditional guarantees. Retain the pilot's inclusive-score APS
variant for comparability, including empty sets; do not call it an exact paper reproduction.

## Decision policy and cost

Compare force-all, confidence-only, quality-only, and quality+confidence.
The confidence threshold is fitted to 90% nominal acceptance on clean tuning predictions;
report actual acceptance on holdout. The quality gate accepts at most 2 missing ratings
out of 14 (at least 12 observed); all three digital-service fields missing implies review.
The digital-group rule is redundant with max_missing=2. It adds no separate evidence.

This is a hand-written validation envelope, not a learned out-of-distribution detector.
Digital outage therefore causes 100% review by construction: accepted error is undefined
(null/NA), not zero, and no automatic service has been recovered. Performance must always
be shown alongside review burden. Keep the review-all baseline visible.

To diagnose whether gains come merely from rejecting more records, compare confidence
ranking at exactly the same accepted count within each scenario. This matched-count
comparator uses holdout confidence order, not labels, but is still retrospective and is
not advertised as a fixed deployable threshold. Include a random-rejection expectation
at the same count. For zero accepted rows, all accepted-error denominators stay undefined.

Prespecified sensitivity costs c in [0.01,0.05,0.20,0.50]:
  cost/record = automatically accepted errors/total + c * review_count/total.
Assume automatic error cost1 and perfect human review only for this illustrative calculation.
No measured currency, labour time, human accuracy, or business utility claim. Same-row cost
differences can be paired; no conclusion of policy dominance without checking the cost grid.

## Evidence and reporting

Write config/source/split hashes, all arms/seeds/scenarios, model fit diagnostics, calibrated
and raw scores, actual decision rates, accepted errors, group diagnostics and data-free
aggregate results. Do not drop negative arms or zero-acceptance scenarios. Compare paired
per-record mean losses across seeds; any bootstrap assumes independent rows and does not
repair source uncertainty. Do not let test results revise this protocol.

The narrative is conditional on evidence: high clean scores -> surprising incomplete-input
failure -> preprocessing confound -> controlled experiment -> decision cost -> remaining gap.
A negative augmentation or gating result is part of the story, not something to hide.
