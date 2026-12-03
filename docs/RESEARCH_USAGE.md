# Research usage

The study is independent of the competition pipeline. Keep the repository/package name
for compatibility; use the experience-reliability command or its Python module.
Use a clone of the v2 release or current main branch. The old release remains available in Git history.

## 1. Inspect example inputs — no model or private data

```bash
pip install -e .
python -m airline_satisfaction.research.cli inspect-quality --input examples/reliability_inputs.csv
```

This reports missing/invalid service ratings and whether an observed overall answer is
available. It returns no probability. Passing the rule means only eligibility for research
scoring, not a guarantee of accuracy or proof of deployment readiness.

## 2. Run the controlled study

Install a PyTorch build compatible with the local hardware first (CPU is sufficient), then:

```bash
pip install -e ".[research,dev]"
python -m airline_satisfaction study --smoke --device cpu --out artifacts/my_smoke
python -m airline_satisfaction study --device cpu --out artifacts/my_controlled_run
python -m airline_satisfaction.research.cli report --run artifacts/my_controlled_run --out reports/my_controlled_report
```

The full run needs the source survey train.csv and test.csv under data/original for legacy
pilot reproducibility; v2 itself only reads source train.csv and reconstructs the pilot's
development partitions, then takes a holdout from its unused rows. The source train hash
is fixed in the [config](../research/experience_reliability/controlled_v2.json); do not
remove that check to make incompatible data appear reproducible.

Download the survey only from its [documented source](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction),
check the applicable terms, and retain its supplied file boundary. No competition data,
API token or downloaded model is required by the study. Raw data are not redistributed.

The examples above explicitly choose CPU. Omit the override only to use the published config’s CUDA setting; smoke defaults to CPU. The effective device is recorded.

Existing runs are not overwritten. Use a new output directory. Raw predictions, ids and
partition manifests remain under ignored artifacts. The public-style report contains
aggregate results only.

## 3. Read the evidence explorer

Open the generated evidence.html directly in a browser. It is an offline report, not an
inference server: changing a selector displays a different completed experiment, not a
new model prediction. It makes no requests to an external service.

The control selectors show missingness scenario, model arm, policy and assumed review cost.
Always read coverage alongside conditional accepted error. If no records are accepted,
accepted error is NA, not zero. Costs assume perfect human review and are not currency or
measured staffing costs.

## 4. Official annual SFO surveys

This is a separate airport-rating task, not a direct external score for the old airline model.
The source downloader validates official metadata, file schemas and pinned historical CSV hashes.

```bash
python -m airline_satisfaction.research.cli fetch-sfo --out data/external/sfo
python -m airline_satisfaction.research.cli fetch-sfo --offline --out data/external/sfo
python -m airline_satisfaction sfo-study --device cpu --out artifacts/my_sfo_run
python -m airline_satisfaction.research.cli sfo-report --run artifacts/my_sfo_run --out reports/my_sfo_report
```

If your network requires it, pass your own --proxy URL explicitly to fetch-sfo. The tool never
starts a proxy, changes system settings, or stores that address. An endpoint failure is not
proof the official data are universally unavailable. See [source details](../research/sfo_transfer/README.md).
A source version/hash change requires audit, not disabling checks to force a run.

## 5. Synthetic mechanism data

```bash
python -m airline_satisfaction.research.cli synthetic-suite --out artifacts/my_synthetic_suite
python -m airline_satisfaction.research.synthetic --rows 5000 --seed 42 --regime shifted --missingness MNAR --rate 0.3 --out artifacts/my_mnar
```

These are fictional mathematical data, not a source-data-trained generator or real passengers.
The suite exports9,500 unique simulation IDs in18,500 rows, because test missingness variants
are paired. All rows/manifests are explicitly marked synthetic; true_probability, identifiers,
provenance and target must be excluded from model inputs. Use only feature_columns.
The SFO annual test contains no synthetic data. [Generator details](../research/synthetic_mechanisms/README.md).

## 6. Tests

```bash
python -m pytest -q
python -m ruff check src tests api scripts
python -m ruff format --check src tests api scripts
```

TabM-specific tests require research extras. The CPU CI workflow is configured for those
small synthetic tests; no large dataset is put into CI.

## Legacy isolation

The airline-satisfaction CLI and api.main remain explicit historical interfaces requiring
legacy/API extras and separately obtained compatible artifacts. The current Dockerfile
runs only the model-free research CLI; no legacy model ships in the release tree. Their positive label is satisfied=1 and they use 21 raw predictors.
The first research track uses neutral OR dissatisfied=1 with22 source predictors. The official
SFO track instead uses low overall airport rating=1 and42 encoded Q7 fields. Synthetic records
have their own explicit mechanism. Do not mix models, calibrators, input contracts or claims
between these tasks. See [legacy notes](legacy/INDEX.md).
