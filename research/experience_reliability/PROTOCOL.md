# Experience reliability: pilot protocol

Status: local research branch. No change to the public competition release.

## Question

When a post-flight survey's overall satisfaction answer is withheld, how do a strong tree
baseline and a recent tabular neural network differ in probability quality, abstention,
and sensitivity to missing service answers? This is an offline research task, not a claim
of flight-before-departure prediction, causal service improvement, or deployed business value.
If overall satisfaction is available, use that answer rather than infer it.

## Sources and task change

- Use only the separately released [airline survey](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction).
  The page credits a cleaned version of [John D's data](https://www.kaggle.com/datasets/johndddddd/customer-satisfaction).
  Collection institution, dates, airline identity, and redistribution rights remain unverified.
  The listing says Other (specified in description), not CC0. Do not relabel this dataset as
  a verified real-airline or Invistico sample.
- Keep the supplied train/test boundary. Use the original 22 predictor columns, including
  Inflight service, rather than the competition's 21-column subset. Remove id and CSV index.
- Positive class is **neutral or dissatisfied**, not dissatisfaction alone. This reverses
  the legacy competition code's positive class. Never reuse the exported competition model.
- Keep rating zero unchanged (the source describes zero as not applicable for wifi).
  It must not silently become missing or evidence of dissatisfaction.
- No competition rows, external OOF predictions, teacher, target-rate tables, or ensemble stack.
  The old source loader concatenates source train/test and is deliberately not called.
- The old competition teacher used these source test labels. They are quarantined from all
  new fits, but this is NOT a claim that this benchmark was never seen during earlier research.
  Independent validation requires another source, e.g. the official annual
  [SFO survey](https://catalog.data.gov/dataset/2017-sfo-customer-survey).
  SFO concerns airport experience; it needs its own label definition and harmonisation.

## Partition contract (fixed before model results)

The source train partition is stratified into disjoint sets: 20,000 model-fit, 4,000 tuning,
4,000 probability-calibration, 4,000 conformal-calibration. Unused source-train rows remain unused.
All 25,976 source-test rows form the pilot test set. Exact duplicate predictors are deduplicated
within sources; cross-split duplicate ids or exact predictor records cause failure. Near-duplicate
and unobserved collection dependencies remain limitations. The split seed is 20261202 and is
unchanged across training seeds 42, 43, 44.

| Component | May use labels from |
| --- | --- |
| Numerical/categorical preprocessing | model-fit only |
| Model weights | model-fit only |
| Early stopping | tuning only |
| Temperature/sigmoid/isotonic parameters | probability-calibration only |
| Calibration-method selection | tuning only (minimum log loss) |
| Conformal quantile | conformal-calibration only |
| Automatic-decision confidence threshold | tuning only |
| Final reporting | test only; never fed back into this run |

The methods are **adaptations evaluated under a new protocol**, not reproductions of the
papers' numerical benchmark results. No hyperparameter sweep or performance target is promised.
Both models get the same data and one predeclared configuration, not equal wall-clock time.

## Models and literature

- [CatBoost, NeurIPS 2018](https://arxiv.org/abs/1706.09516): depth 6, up to 600 CPU iterations,
  native four categoricals; Flight Distance stays numeric. No competition-specific categories.
- [TabM, ICLR 2025](https://arxiv.org/abs/2410.24210): official tabm 0.0.3,
  ordinary TabM (not TabM-dagger / numeric-embedding variant), k=8, width=128, three blocks,
  up to 40 epochs. Per-member BCE, average sigmoid predictions. Validation-logloss early stopping.
  Train-only median imputation, scaling, categorical vocabularies. A small resource configuration,
  not the full paper's tuning budget.
- [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html): temperature scaling
  on binary logits, compared with identity, sigmoid, isotonic. Temperature does not improve AUC
  by design. Tree probabilities are converted to clipped log-odds, not divided directly by T.
- [Romano et al., NeurIPS 2020](https://arxiv.org/abs/2006.02544): APS compared with LAC;
  deterministic conservative tie handling, finite-sample quantile rank ceil((n+1)(1-alpha)).
  alpha 0.05/0.10 are fixed. RAPS/CRC are not implemented in this first pilot: multiclass
  regularisation is not automatically helpful for two classes; CRC needs a suitable monotone loss.

## Evaluation

For both models, retain all four calibration variants' clean-test scores; choose the operational
variant on tuning, not on test. Report AUROC, average precision (non-satisfied as positive), NLL,
Brier, equal-width 15-bin ECE as a diagnostic, calibration plots, and seed variation.

Fit confidence cutoffs for nominal 50/75/90/100% automatic coverage on tuning. On test report the
**actual** accepted fraction, accepted error, abstention, and whether the errors differ by class,
customer type, travel purpose, and gender. Error-versus-coverage curves obtained by sorting test
confidence are diagnostics only, not deployed guarantees.

Conformal outputs report marginal coverage, prediction-set size, empty/singleton/doubleton rates,
and class/customer-segment coverage. Singleton error is reported separately. A 90% conformal set
coverage statement is NOT 90% accepted accuracy or a guarantee for each subgroup.

Test missingness is deliberately simulated: 10% and 30% MCAR removal of service ratings,
and simultaneous outage of wifi/online-booking/online-boarding answers. The same masks are reused
for every model/seed. Training, probability calibrators, conformal quantiles, and confidence cutoffs
stay frozen. Under these shifts, exchangeability is broken: only empirical coverage is reported.
This is not a study of real survey nonresponse or missing-not-at-random behaviour.

## Deliverables and decision

The command will save source hashes, a private id/hash partition manifest, full metric JSON,
per-seed predictions (gitignored), model configuration/environment, and plots. Raw surveys and
row-level predictions are never published. The short pilot report must include negative results.
Promote the direction only if the reliability/performance/cost tradeoff justifies it; newer models
need not win. A real independent dataset and a clarified use case remain mandatory before production.
