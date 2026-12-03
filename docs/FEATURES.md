# Features: inputs, outputs and what is available today

[English overview](../README.md) · [中文首页](../README.zh-CN.md) · [Setup and data](RESEARCH_USAGE.md)

## At a glance / 功能总览

| Capability | What you provide | What you receive | Prerequisites |
|---|---|---|---|
| Input inspection / 输入检查 | CSV in the controlled airline questionnaire's column names | Row action, missing-rating count/list, invalid-rating list and reason | Base installation; no trained model, GPU or real source data |
| Controlled model study / 缺题对照 | The documented airline-survey source and versioned config | Fresh CatBoost/TabM models evaluated as four pipelines over clean and missingness conditions; saved arrays/configs/metrics | Source data, research extra, CPU or compatible CUDA |
| Verified offline explorer / 离线报告 | A completed study directory, or the published HTML asset | Machine metrics, CSV tables, figures, interactive aggregate HTML | Downloaded HTML needs only a browser; rebuilding needs local run artifacts |
| Official annual transfer / 官方跨年测试 | Official SFO files with pinned hashes | Separate2016→2017 airport-rating comparison, weights and class coverage | Public files, research extra for TabM |
| Synthetic stress fixtures / 合成压力数据 | Seed, regime and missingness mechanism | Explicitly fictional CSVs, oracle/provenance fields and manifests | Base installation; no real source data |

**Not implemented as a product:** a pretrained research prediction API, real-time alerts,
a live airline dashboard, automatic service recommendations, a learned OOD detector or a
certified review policy. The older API belongs to the [legacy task](legacy/INDEX.md).

## 1. Inspect a questionnaire CSV

```bash
experience-reliability inspect-quality \
  --input examples/reliability_inputs.csv \
  --output artifacts/input_checks.csv
```

The example file is hand-written; it is not a sample of source respondents. Current checks
cover14 service-rating columns: missing values, numeric conversion and the0..5 range,
plus whether an overall answer already exists. It does not validate all demographics,
all category values, integer rating granularity or every field needed for later training.
A wholly missing rating column counts as unanswered. Zero is observed, not automatically blank.

| Output action | Interpretation / 含义 |
|---|---|
| `eligible_for_research_scoring` | The declared input rule passed, not a model prediction or an accuracy guarantee |
| `review_or_recollect` | Rating answers are outside the range/conversion checks, or too many are missing |
| `use_observed_answer` | A recognized overall answer already exists; use it rather than infer it |
| `check_label_definition` | An overall answer exists but differs from this study's label vocabulary |

No probability is returned. The CLI explicitly prints `model_loaded: false` and
`not_a_prediction: true`. The input-quality picture on the README is a presentation of
these actual actions, not a screenshot of an unimplemented inference service.

## 2. Fit and compare model pipelines

```bash
python -m pip install -e ".[research,dev]"
experience-reliability study --smoke --device cpu --out artifacts/my_smoke
experience-reliability study --device cpu --out artifacts/my_full_run
experience-reliability report --run artifacts/my_full_run --out reports/my_results
```

Prepare the source survey as described in [usage](RESEARCH_USAGE.md). Even `--smoke` reads
and checks that source file; it is a short pipeline check, not a source-data-free simulator.
The smoke scores are not evidence of a trained production model's quality.

The full controlled study fits CatBoost/ordinary TabM with and without missingness training
views. It separates fitting, tuning, probability calibration, conformal calibration and
holdout reporting. Missingness masks are shared across arms, preprocessing is fitted only
on model-fit records, and effective CPU/CUDA overrides are saved. It never loads the old
competition teacher, OOF predictions or weights.

Private outputs stay under ignored artifacts: split identifiers, per-record predictions,
free-form logs and completed-run JSON. Only reviewed aggregate tables and figures belong
in a PR. Completed runs are not silently replaced; use a new directory.

## 3. Inspect completed results interactively

[Download evidence.html](https://github.com/Fanwu-long/airline-satisfaction/releases/download/v2.0.0/evidence.html)
and open it locally. No installation, survey upload or network request is needed.

The controls select a completed model arm, input condition, policy and assumed review cost.
Cards show actual automatic acceptance, errors per1,000 total records, review burden and
cost/record. Expand the tables for all arms, same-count confidence diagnostics and uncertainty.
Changing a control selects existing aggregates; it does not run a model on your questionnaire.

Rebuilding with `report` writes metrics.json, performance/policies/costs/matched.csv,
PNG figures and evidence.html. It verifies available prediction arrays first. The human-authored
research narratives are separate interpretations, not generated automatically by this command.

## 4. Work with official annual data

```bash
experience-reliability fetch-sfo --out data/external/sfo
experience-reliability sfo-study --device cpu --out artifacts/my_sfo_run
experience-reliability sfo-report --run artifacts/my_sfo_run --out reports/my_sfo_report
```

[Official sources and labels](../research/sfo_transfer/README.md) differ from the airline
questionnaire. It predicts low **overall airport rating**, not airline dissatisfaction.
Training/calibration uses2016 RUNID-separated groups;2017 is the annual test. Separate blank
and not-applicable indicators avoid treating code6 as a high score. Weights are secondary
assessment weights, not predictors. Annual/group shift does not inherit a future guarantee.

## 5. Generate mechanism-controlled fixtures

```bash
experience-reliability synthetic-suite --out artifacts/my_synthetic_suite
python -m airline_satisfaction.research.synthetic --rows 5000 --seed 42 --regime shifted --missingness MNAR --rate 0.3 --out artifacts/my_mnar
```

The [suite](../research/synthetic_mechanisms/README.md) is mathematical, not fitted to actual
passenger records and not LLM-labelled. The full suite has9,500 unique fictional IDs in18,500
rows because test cohorts have paired complete/MCAR/MAR/MNAR views. The labels are created
before masks; audit/oracle/provenance columns are excluded from inputs by the feature allowlist.
A true-probability column is for auditing the known mechanism, never an extra predictor.

## Why these methods are useful—and where the advantage stops

| Design | Useful advantage | Evidence / limit |
|---|---|---|
| Train-only imputation + missing flags + masked training views | Improves probability quality when some ratings disappear | Mean NLL down32.6%/38.6% at30% simulated missingness, but clean-input NLL increases |
| Report coverage, error count and review cost together | Shows whether a lower error rate merely shifts work to humans | The simple gate costs more than confidence alone under one stated cost; not an endorsed policy |
| Marginal + class-conditional coverage checks | Exposes a minority-class failure hidden by a high overall number | SFO low-rating coverage63–68% despite overall≈90%; a detected problem, not a solved guarantee |
| Frozen configs, source hashes, shared masks and independent numerical checks | Makes comparisons auditable and repeatable | Not a substitute for source independence, new years, rights or bitwise replay |
| Separate synthetic mechanisms | Tests MCAR/MAR/MNAR assumptions without pretending invented data are observations | Simulation cannot establish real nonresponse robustness |

[Figure data and generation notes](../reports/figures/readme/README.md) ·
[Protocols](INDEX.md#protocols-and-results) · [Environment contract](ENVIRONMENTS.md)
