# Documentation

Start with [ReviewFlow](../README.md) / [中文首页](../README.zh-CN.md).
The current product is a local routing and review desk. The earlier passenger-experience
studies remain a separate track: [English](RESEARCH.md) / [中文](RESEARCH.zh-CN.md).
Neither is a hosted prediction service.

## Choose a path

| You want to… | Read / run |
|---|---|
| Route model scores with a finite review budget | [ReviewFlow story](REVIEWFLOW.md) / [中文](REVIEWFLOW.zh-CN.md); [quick start](QUICKSTART.md); `reviewflow serve` |
| Review the full held-back queue | [Pilot protocol](../research/reviewflow/human_pilot/PROTOCOL.md) |
| Read the v2 extension (interval rule, stability, methods, second dataset) | [Protocol](reviewflow/EXP_V2_PROTOCOL.md), [reports](../research/reviewflow/exp_v2/) |
| Read the frozen BANKING77 measurement | [Protocol](reviewflow/BENCHMARK_PROTOCOL.md), [aggregates](../research/reviewflow/benchmark_summary.txt) |
| Understand available research functions and contracts | [Feature guide](FEATURES.md) with commands and prerequisites |
| Inspect fictional questionnaire inputs | [Examples](../examples/README.md); no data or model needed |
| Install, choose CPU/GPU, or reproduce | [Usage](RESEARCH_USAGE.md) and [environments](ENVIRONMENTS.md) |
| Understand the research story | [English](RESEARCH_STORY.md) / [中文](RESEARCH_STORY.zh-CN.md) |
| Trace headline claims to files | [Evidence map](EVIDENCE_MAP.md) |
| Download verified public surveys | [SFO source guide](../research/sfo_transfer/README.md) |
| Create fictional MCAR/MAR/MNAR fixtures | [Synthetic mechanisms](../research/synthetic_mechanisms/README.md) |
| Propose a fix or new experiment | [Contributing](../CONTRIBUTING.md), [maintenance](../MAINTENANCE.md) |
| Report a vulnerability or disclosure | [Security](../SECURITY.md) |

## Protocols and results

| Track | Fixed protocol / config | Reviewed aggregate evidence | Boundary |
|---|---|---|---|
| ReviewFlow intent routing | [Protocol](reviewflow/BENCHMARK_PROTOCOL.md) / [decisions](reviewflow/DECISIONS.md) | [Aggregates](../research/reviewflow/benchmark_results.json), [summary](../research/reviewflow/benchmark_summary.txt), [sources](../research/reviewflow/banking77_sources.json) | One TF-IDF baseline; no human review traces, cost or production claim |
|---|---|---|---|
| Controlled airline-survey follow-up | [Protocol](../research/experience_reliability/CONTROLLED_V2.md) / [config](../research/experience_reliability/controlled_v2.json) | [中文 report](../research/experience_reliability/controlled_results/REPORT.zh-CN.md), [metrics](../research/experience_reliability/controlled_results/metrics.json), [QA](../research/experience_reliability/controlled_results/QA.md) | Same-source holdout, simulated missingness, historical source-label exposure |
| SFO 2016 → 2017 | [Protocol](../research/sfo_transfer/PROTOCOL.md) / [config](../research/sfo_transfer/protocol.json) | [中文 report](../research/sfo_transfer/results/REPORT.zh-CN.md), [metrics](../research/sfo_transfer/results/metrics.json), [sources](../research/sfo_transfer/source_manifest.json) | Different airport-rating target; only two historical years |
| Mechanistic simulation | [Definition](../research/synthetic_mechanisms/README.md) | [Manifest](../research/synthetic_mechanisms/suite_manifest.json) | Fictional data, not independent empirical validation |
| Initial pilot | [Protocol](../research/experience_reliability/PROTOCOL.md) | [Report](../research/experience_reliability/results/REPORT.zh-CN.md), [post-hoc diagnostic](../research/experience_reliability/POSTHOC_DIAGNOSTIC.md) | Exploratory history; not relabelled as the controlled study |

The [offline explorer](../research/experience_reliability/controlled_results/evidence.html)
is a single downloadable HTML file. GitHub displays HTML source, not a live application;
use the v2.0.0 release asset or save the file and open it locally. It contains only aggregates.

## Repository layout

```text
src/airline_satisfaction/research/  # independent CLI, data contracts, experiments, verification
research/                        # frozen protocols, source hashes, aggregate results
examples/                        # hand-written inputs, never source-survey rows
tests/                           # synthetic-fixture tests; no private datasets in CI
scripts/                         # documentation, browser, package and release audits
.github/                         # event-driven CI and contribution templates
docs/legacy/                     # clearly marked competition history
```

Legacy modules outside research/, the api/ directory and the old notebook are retained
only for historical reproduction with explicit extras. The current Dockerfile runs the
model-free research CLI. No legacy weights ship in the current tree. Read
[the legacy boundary](legacy/INDEX.md) before using old scores, labels or artifacts.

## Reading results responsibly

NLL is negative log likelihood (lower is better); seed SD measures optimization variability
on one split. Marginal prediction-set coverage is not subgroup coverage or accepted accuracy.
Accepted error is undefined when zero records are accepted. Review costs assume perfect
human review; no operational savings are measured. These rules also apply to screenshots,
release descriptions and derived presentations.