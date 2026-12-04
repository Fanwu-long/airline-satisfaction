![Passenger Experience Reliability](reports/figures/research_header.svg)

# Passenger Experience Reliability

[![CI](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10–3.14-356C8C)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/Code-MIT-00877e)](LICENSE)

**Inspect incomplete survey answers, compare robust models, and see the cost of automatic decisions.**

A local research toolkit with a CSV input checker, reproducible CatBoost/TabM experiments,
an offline results explorer, official annual-survey evaluation and a synthetic-data generator.
It helps answer three practical questions: **what is missing, what changes the prediction
quality, and how much review does a decision policy require?**

[中文](RESEARCH.zh-CN.md) · 这是保留的研究线，当前产品见 [ReviewFlow](REVIEWFLOW.md) · [Feature guide](docs/FEATURES.md) · [Documentation](docs/INDEX.md) · [Methods and evidence](#where-the-method-helps)

> This is an offline research toolkit, not a deployed passenger-risk service. The input
> checker does not load a prediction model. Experiments fit their own models; no pretrained
> research model is bundled. If an overall survey answer exists, use it rather than infer it.

## What you can do

| Capability | Input → output | How to use it |
|---|---|---|
| **Check questionnaire inputs** | CSV → one action per row, missing-rating count/names and invalid-rating reasons | `inspect-quality`; works immediately, no survey download or GPU |
| **Compare models and missingness handling** | Source survey + fixed config → CatBoost/TabM fits, clean/missing-input metrics, calibration and prediction-set diagnostics | `study`, then `report`; source data and `.[research]` required |
| **Explore the decision trade-off visually** | Completed aggregate results → actual acceptance, errors/reviews per 1,000 and assumed cost | Download the HTML below; no installation, upload or server |
| **Evaluate on an official later-year survey** | SFO 2016 training/calibration + 2017 test → separate airport-rating metrics, weighted checks and class coverage | `fetch-sfo` → `sfo-study` → `sfo-report` |
| **Generate controlled stress-test data** | Seed + known mechanism → fictional CSVs and provenance/parameter manifests | `synthetic-suite`; MCAR/MAR/MNAR and shifted mechanisms, no real source data |

The checker examines **14 service ratings and an available overall answer**, not every
possible questionnaire field. “Eligible” means an input rule passed—not a prediction,
certified reliability or out-of-distribution detection. [Inputs, outputs and prerequisites](docs/FEATURES.md).

## See an input become an explicit action

![Actual input checker actions on hand-written fictional examples; no model predictions](reports/figures/readme/input_output.png)

This table is rendered from the actual checker function on [six hand-written examples](examples/reliability_inputs.csv).
Missing ratings, an out-of-range value and an already known answer produce different actions;
a not-applicable zero is not silently treated as a blank. No real survey row is displayed.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
experience-reliability inspect-quality --input examples/reliability_inputs.csv --output artifacts/input_checks.csv
```

### Explore without installing anything

[Download the offline explorer](https://github.com/Fanwu-long/airline-satisfaction/releases/download/v2.0.0/evidence.html)
and open it in your browser. Choose a model, missingness scenario, policy and review cost;
the cards update from **completed experiments**, not a live model prediction.

[![Offline explorer showing acceptance, automatic errors, review burden and assumed cost](reports/figures/explorer_preview.png)](https://github.com/Fanwu-long/airline-satisfaction/releases/download/v2.0.0/evidence.html)

The file contains only aggregates, runs offline and sends no questionnaire to a server.
GitHub displays HTML source; download the file to interact with it. [Explorer source](research/experience_reliability/controlled_results/evidence.html).

## Where the method helps

### 1. Train for missing answers—not just complete records

Both model families share train-only median filling and explicit missingness indicators.
The augmented arm sees a clean view and a 15%-masked view of each training record; the plain
arm sees two clean copies. This controls preprocessing and training-row count.

![Three-seed mean NLL before and after missingness augmentation; missing-input improvement and clean-input penalty are both shown](reports/figures/readme/missingness_gain.png)

On the **same fixed 20,000-record holdout with 30% simulated missing ratings**, the mean NLL
falls **32.6% for CatBoost** and **38.6% for TabM** relative to their unaugmented pipelines.
NLL measures probability quality; these are **not accuracy gains** or a universal model ranking.
Complete-input NLL rises by 7.8% and 1.4%, respectively, so the improvement is not free.

| Pipeline | Complete NLL ↓ | 30% missing NLL ↓ |
|---|---:|---:|
| CatBoost, plain | 0.09976 | 0.24971 |
| CatBoost, augmented | 0.10758 | 0.16818 |
| TabM, plain | 0.09542 | 0.25520 |
| TabM, augmented | 0.09674 | 0.15657 |

Means of three training seeds on one same-source split, with frozen calibration selection.
No legacy teacher, public OOF or test-driven seed selection. [Protocol](research/experience_reliability/CONTROLLED_V2.md) · [Full results](research/experience_reliability/controlled_results/REPORT.zh-CN.md).

### 2. Compare errors and review work together

A lower accepted error rate can simply mean that a policy rejects more records. The toolkit
keeps **automatic errors, actual acceptance and review load on the same denominator**, adds
same-count confidence diagnostics, and makes the assumed review cost explicit.

![Measured automatic errors, reviews and illustrative cost for two fixed policies on the same records](reports/figures/readme/review_tradeoff.png)

For augmented TabM with 30% missing ratings, confidence alone accepts 85.77%; quality plus
confidence accepts 14.24%. The latter reduces automatic errors but sends far more records
to review. At error cost 1 and perfect-review cost 0.05, its cost is **0.04496 per record**,
versus **0.02613** for confidence alone. **The advantage is inspectable decision accounting,
not proof that the quality gate is better.** Review costs are hypothetical, not measured savings.
If nothing is accepted, conditional error is **NA**, never “zero-error automation.”

### 3. Reveal reliability gaps that an overall score hides

The official SFO task fits/calibrates on 2016 survey batches and tests on 2,688 valid 2017
responses. It estimates a **low overall airport rating (Q7ALL 1–3)**, not the airline-survey
“neutral or dissatisfied” label. Blank 0 and not-applicable 6 remain distinct.

![Official annual airport-survey LAC coverage showing the gap between all respondents and the low-rating class](reports/figures/readme/annual_coverage_gap.png)

Class-specific reporting reveals a gap that marginal coverage misses. It **detects a
limitation; it does not solve it**. The prespecified non-random APS variant returns both
classes for every record—100% coverage, but no useful single-label answer.

| Model | 2017 AUROC | NLL ↓ | LAC overall coverage | LAC low-rating coverage |
|---|---:|---:|---:|---:|
| Logistic regression | 0.9055 | 0.28581 | 90.51% | 66.18% |
| CatBoost | 0.9114 | 0.27231 | 90.29% | 63.35% |
| TabM | 0.9070 | 0.27782 | 91.01% | 68.40% |

[Annual report](research/sfo_transfer/results/REPORT.zh-CN.md) · [Official sources and hashes](research/sfo_transfer/source_manifest.json).

### 4. Make results auditable, not dependent on a leaderboard

Fixed protocols isolate fitting, tuning, probability calibration, conformal calibration
and testing. Source/split hashes, seeds, effective configs, raw/selected aggregate metrics
and numerical verifiers make each headline traceable. Negative arms and costs remain visible.
This improves **inspection and reproducibility**, not external validity by itself.

The separate [synthetic suite](research/synthetic_mechanisms/README.md) has **9,500 unique
fictional IDs / 18,500 rows including paired masks**. It lets you vary MCAR/MAR/MNAR and
mechanism shift without relabelling invented people as real evidence. None enters SFO validation.

## Reproduce or extend

```bash
# Install a hardware-compatible PyTorch build first, then:
python -m pip install -e ".[research,dev]"
# Requires the documented source survey; smoke is not a source-data-free simulation:
experience-reliability study --smoke --device cpu --out artifacts/my_smoke
# Generate fictional fixtures without source-survey data:
experience-reliability synthetic-suite --out artifacts/my_synthetic_suite
```

Run from the clone root. See [feature-specific commands](docs/FEATURES.md),
[installation and data setup](docs/RESEARCH_USAGE.md), [environment contract](docs/ENVIRONMENTS.md)
and [documentation index](docs/INDEX.md). The report command exports machine metrics, CSVs,
plots and HTML; the narrative research reports are separately authored interpretations.

## Methods, evidence and limits

Built on [CatBoost, NeurIPS 2018](https://arxiv.org/abs/1706.09516),
[ordinary TabM, ICLR 2025](https://arxiv.org/abs/2410.24210),
[temperature scaling, ICML 2017](https://proceedings.mlr.press/v70/guo17a.html), and
[LAC / a documented non-random inclusive APS variant, NeurIPS 2020](https://arxiv.org/abs/2006.02544).
This is a controlled application and failure-analysis toolkit, **not a new classifier or theorem**.

- [Research story](docs/RESEARCH_STORY.md), [evidence map](docs/EVIDENCE_MAP.md), [protocols and reports](docs/INDEX.md#protocols-and-results).
- [Contributing](CONTRIBUTING.md), [maintenance](MAINTENANCE.md), [security](SECURITY.md), [changelog](CHANGELOG.md).
- The airline source has unresolved provenance; the SFO task has only two historical years,
  an investigator-defined target threshold and incomplete sampling design. No causal service,
  production safety, future-year, subgroup-coverage or business-return guarantee is made.
- The [legacy competition interface](docs/legacy/INDEX.md) remains separate. Current tree:
  no raw surveys, per-record predictions or legacy model blobs; existing Git history is retained.
  Code [MIT](LICENSE); [data retain source terms](data/README.md).