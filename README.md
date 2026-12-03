![Passenger Experience Reliability](reports/figures/research_header.svg)

# Passenger Experience Reliability

[![CI](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10–3.14-356C8C)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/Code-MIT-00877e)](LICENSE)

**When should an incomplete questionnaire stop being an automatic prediction?**

This repository studies missing answers, probability calibration and the cost of review.
It keeps three evidence tracks separate: a controlled airline-survey experiment, an official
SFO annual airport-survey transfer, and fictional data with known missingness mechanisms.
If an overall answer is already available, use it—an inferred label is not an observed response.

[中文](README.zh-CN.md) · [Documentation](docs/INDEX.md) · [Research story](docs/RESEARCH_STORY.md) · [Changelog](CHANGELOG.md)

## Start in two minutes

From a repository clone, with Python 3.10–3.14:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
experience-reliability inspect-quality --input examples/reliability_inputs.csv
```

No GPU, survey download, credentials or prediction model is needed. The six hand-written
examples distinguish missing answers, invalid ratings, not-applicable zero and an already
known overall answer. This is an **input check**, not an accuracy guarantee.

**Explore the completed experiments:** [download the offline explorer](https://github.com/Fanwu-long/airline-satisfaction/releases/download/v2.0.0/evidence.html)
and open it in a browser. It contains aggregate results only; no upload, server or network
connection is required. [Explorer source](research/experience_reliability/controlled_results/evidence.html).

[![Offline explorer preview](reports/figures/explorer_preview.png)](https://github.com/Fanwu-long/airline-satisfaction/releases/download/v2.0.0/evidence.html)

## The finding that changed the project

The first pilot reached about **0.994 AUROC** on complete questionnaires. Under a simulated
three-question outage, the original pipeline still accepted **99.81%** of records, but
**56.02% of accepted predictions were wrong**. A post-hoc train-median imputation check
closed much of the apparent gap between model families. We therefore controlled the
preprocessing before attributing robustness to a newer architecture.

### Missingness augmentation helps—but is not free

Four prespecified arms share train-only imputation and 14 missingness indicators. Three
training seeds use the same 20,000-record same-source holdout; no legacy teacher or public OOF.

| Pipeline | Complete NLL ↓ | 30% ratings missing NLL ↓ |
|---|---:|---:|
| CatBoost, plain | 0.09976 | 0.24971 |
| CatBoost, augmented | 0.10758 | 0.16818 |
| TabM, plain | 0.09542 | 0.25520 |
| TabM, augmented | 0.09674 | 0.15657 |

The benefit under simulated missingness comes with a small complete-data penalty.
A simple completeness gate was **not** a universal improvement: for augmented TabM under
30% missingness, quality+confidence accepted only 14.24% of records, versus 85.77% for
confidence alone. At assumed review cost 0.05 per automatic-error cost of 1, the gate cost
**0.04496 per record**, versus **0.02613**. Perfect human review is an assumption, not a
measured business result. Rejecting everything means 100% review and accepted error **NA**.

[Controlled report](research/experience_reliability/controlled_results/REPORT.zh-CN.md) ·
[Frozen protocol](research/experience_reliability/CONTROLLED_V2.md) ·
[First pilot](research/experience_reliability/results/REPORT.zh-CN.md) ·
[Post-hoc diagnostic](research/experience_reliability/POSTHOC_DIAGNOSTIC.md)

### Overall coverage can hide the people you care about

The separate official SFO task trains/calibrates on 2016 RUNID-separated batches and tests
on 2,688 valid 2017 responses. It predicts **low overall airport rating (Q7ALL 1–3)**, not
“airline dissatisfaction.” Blank 0 and not-applicable 6 are encoded separately.

| Model | 2017 AUROC | NLL ↓ | LAC overall coverage | LAC low-rating coverage |
|---|---:|---:|---:|---:|
| Logistic regression | 0.9055 | 0.28581 | 90.51% | 66.18% |
| CatBoost | 0.9114 | 0.27231 | 90.29% | 63.35% |
| TabM | 0.9070 | 0.27782 | 91.01% | 68.40% |

Marginal coverage near 90% is **not** 90% coverage for low ratings. The prespecified
non-random APS variant returned both classes for every record: 100% coverage, no useful
single-label decision. These are fixed small configurations, not SOTA claims.

[Annual study](research/sfo_transfer/README.md) · [Results](research/sfo_transfer/results/REPORT.zh-CN.md) ·
[Official sources and hashes](research/sfo_transfer/source_manifest.json)

## Reproduce, inspect, or extend

| Goal | Entry point |
|---|---|
| Run a CPU smoke / full study | [Research usage](docs/RESEARCH_USAGE.md) — install `.[research]`; smoke defaults to CPU, full runs accept `--device cpu` |
| Get official SFO files | `experience-reliability fetch-sfo` — pinned files, optional explicit proxy, no hidden downloads |
| Generate fictional MCAR/MAR/MNAR data | [Synthetic mechanisms](research/synthetic_mechanisms/README.md) — 9,500 unique IDs, 18,500 rows including paired variants |
| Understand the evidence | [Evidence map](docs/EVIDENCE_MAP.md) and [protocols](docs/INDEX.md#protocols-and-results) |
| Contribute or maintain | [Contributing](CONTRIBUTING.md), [maintenance](MAINTENANCE.md), [security](SECURITY.md) |

```bash
# Install a compatible PyTorch build first, then:
python -m pip install -e ".[research,dev]"
experience-reliability study --smoke --device cpu --out artifacts/my_smoke
# With source data present; preserves the published configuration in a new run:
experience-reliability study --device cpu --out artifacts/my_controlled_run
```

Run commands from the clone root. Raw surveys, IDs, per-row predictions and downloaded
weights are excluded. New runs record effective configuration and refuse to overwrite
completed runs. Published metrics describe their recorded environment; dependency updates
do not retroactively reproduce the same bits. [Environment notes](docs/ENVIRONMENTS.md).

## Methods and scope

[CatBoost (NeurIPS 2018)](https://arxiv.org/abs/1706.09516),
[ordinary TabM (ICLR 2025)](https://arxiv.org/abs/2410.24210),
[temperature scaling (ICML 2017)](https://proceedings.mlr.press/v70/guo17a.html), and
[LAC / an explicit non-random inclusive APS variant (NeurIPS 2020)](https://arxiv.org/abs/2006.02544).
This is a controlled application and failure analysis, not a new classifier or theorem.

The airline survey has unresolved collection provenance; its holdout was new to the pilot,
not a new population. SFO has official sources but only two historical years, an investigator-defined
label threshold and incomplete sampling-design information. Neither study establishes causal
service improvement, future-year reliability, production safety or real operating savings.
Synthetic records are fictional and never mixed into annual validation. [Data rights](data/README.md).

The repository name is retained for compatibility. Competition-era code is explicitly
[legacy](docs/legacy/INDEX.md); old binaries and raw notebook outputs are absent from this
release tree, while Git history and the original tag remain intact. Code: [MIT](LICENSE).
