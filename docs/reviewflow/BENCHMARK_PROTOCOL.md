# ReviewFlow offline benchmark protocol (pre-registered)

Status: first committed in `6dfde08e0c8481ae9994a10323c6a5574fc8b654`; the first result file followed in `27edb40e8da85656a63a87401a5a3809819851a9`.
Scope: a measurement of model scores, calibration and confidence-based queue ordering.
Not measured: human accuracy, reviewer agreement with independent truth, agent productivity,
cost savings, urgency or department ground truth.

## 1. Question

When a multiclass intent model emits calibrated scores and humans can review only a fixed
fraction of a batch, does ordering the review queue by ascending confidence concentrate model
errors better than reviewing at random? How much does temperature scaling change the reported
probability quality? Which confidence threshold meets a pre-registered accepted-error target?

These are the two claims ReviewFlow needs evidence for:

1. **Routing with a stated risk target is measurable.** A threshold chosen on held-out
   development data reproduces its accepted-error target on untouched test data, at a stated
   coverage cost.
2. **A finite review budget is not spent blindly.** The lowest-confidence slice contains a much
   larger share of model errors than the same-size random slice.

## 2. Data

| Item | Value |
| --- | --- |
| Dataset | BANKING77 (Casanueva et al., ACL 2020 NLP4ConvAI) |
| License | CC-BY-4.0 |
| Source | `https://github.com/PolyAI-LDN/task-specific-datasets` |
| Pinned commit | `57ec275d8078af65b7731c2a98be812d844a6d6b` |
| Files | `banking_data/{train.csv,test.csv,categories.json}` |
| Verified SHA256 | recorded in `research/reviewflow/banking77_sources.json` and re-checked by the benchmark |
| Size | 10,003 train / 3,080 official test / 77 intents |

Raw text stays in the ignored `data/external/banking77/` directory. Only hashes, split sizes,
runtime versions and aggregate metrics are published. Download and verification:

```bash
python scripts/fetch_banking77.py            # set HTTPS_PROXY if required by your network
python scripts/fetch_banking77.py --check    # offline hash and shape verification
```

## 3. Partitions (selection isolation)

The official test split is never used to fit, calibrate or select anything.

| Partition | Source | Share | Purpose |
| --- | --- | --- | --- |
| fit | official train | 70% | TF-IDF vocabulary and classifier weights |
| calibration | official train | 15% | one temperature value |
| policy | official train | 15% | confidence threshold and queue-strategy selection |
| test | official test | 100% | one frozen evaluation after the protocol is committed |

Stratified by intent with `random_state = 20260214` (documented constant, not tuned).
Calibration and policy rows are unseen by the vectorizer: fitting uses the fit partition only.

## 4. Fixed model

```text
TF-IDF word(1,2), sublinear_tf, min_df=2, ngram_range=(1,2)
+ TF-IDF char_wb(3,5), sublinear_tf, min_df=2
+ LogisticRegression(C=4, max_iter=2000, random_state=20260214)
```

Scores are `softmax(decision_function / T)` over sklearn's sorted `classes_`. This is a small,
CPU-only baseline chosen for reproducibility, not a state-of-the-art claim. Stronger text models
(SetFit, sentence-embedding classifiers) are a documented extension point, not part of this run.

## 5. Pre-registered decision rules

**Temperature.** Fit one scalar `T > 0` on the calibration partition by minimising mean NLL with
bounded scalar optimisation over `log T ∈ [log 0.05, log 20]`. No per-class, per-bin or
label-dependent adjustment. Applied to policy and test partitions only.

**Primary routing threshold.** Candidate grid `tau ∈ {0.000, 0.005, ..., 1.000}`. On the policy
partition, accepted error = (`predicted != true`) among rows with `confidence >= tau`; coverage =
their share. Choose the threshold with the **largest coverage whose accepted error is at most
5%**; ties broken by the higher threshold (smaller review volume). If no candidate reaches 5%,
report the review-everything fallback (tau = 1.0) instead of silently relaxing the target.

**Sensitivity analysis.** Repeat the same rule with a 10% accepted-error target, reported
separately. It does not change the frozen primary threshold.

**Review-budget diagnostics.** Budgets `b ∈ {5%, 10%, 20%, 30%}` of the test batch, with three
queue orders:

- `confidence` — ascending top-class confidence (what ReviewFlow queues), ties by record id;
- `random` — expected value of a uniformly random subset of the same size, plus three fixed-seed
  draws to show sampling variation;
- `confidence_desc` — descending confidence, a negative control that should capture almost no
  errors.

Real, human-free quantities are queue error rate, share of all model errors inside the queue and
lift over the random expectation. The **oracle-review** line is explicitly hypothetical: it
assumes a reviewer corrects every queued row with no mistakes, so the residual error rate over
the whole batch becomes `(total errors - captured errors) / n`. It is an upper bound on what a
finite review budget could do, not a measured human result.

## 6. Reported metrics on test

- Always-auto: accuracy, error rate, NLL, Brier score, expected calibration error (10 equal-width
  confidence bins), mean confidence.
- Temperature-calibrated: the same four metrics, so the calibration effect is reported, not
  assumed.
- Frozen-threshold routing: threshold, coverage, accepted error, review volume, plus the 95%
  Wilson interval of accepted error.
- Risk–coverage curve: errors per accepted record for confidence-ordered acceptance (200 points).
- Review-budget table for the three queue orders described above.

## 7. Analysis rules

- The test partition is evaluated once, after this document and the benchmark code are
  committed. Git order is the evidence for that.
- No metric on test may change a model, split, threshold or queue rule afterwards. A changed
  decision requires a new protocol section and a full re-run; it will be reported as such.
- Rounding: rates to four decimals, counts exact. Aggregates only; no test rows, raw texts or
  per-example predictions are written to the repository or to the report.
- A model artifact (`TextModel`) is saved locally for the workbench demo with its SHA256
  manifest; the artifact directory is regenerated by the same command and not committed.

## 8. Reproduction

```bash
python scripts/fetch_banking77.py --check
python -m reviewflow benchmark --data data/external/banking77 --out artifacts/reviewflow/benchmark
```

The command prints a summary, writes `artifacts/reviewflow/benchmark/evaluation.json` and
`artifacts/reviewflow/benchmark/model/` (ignored local artifacts). `research/reviewflow/` keeps
the committed aggregate results and source manifest used by the README figures.

## 9. Known limits

- One small TF-IDF baseline; the queue-concentration result is a property of the scores, so a
  stronger model may show a different curve.
- In-distribution BANKING77 only. No cross-domain, multilingual or deployment drift evidence.
- "Intent" is not urgency, department routing truth or a banking decision.
- The oracle line uses ground-truth labels, which a real reviewer does not have.
- No timestamps or human review traces exist in BANKING77, so no reviewer-quality, agreement,
  deferral-policy or cost model is estimated.
