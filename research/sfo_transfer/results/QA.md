# Data and annual-study verification

## Source acquisition

Six official assets are locally available: two annual CSVs, two Socrata metadata documents,
and two corresponding questionnaire codebooks. All six byte-level SHA256 values match the
[source manifest](../source_manifest.json). Historical CSV and PDF hashes are pinned in the
downloader; source changes or incomplete downloads fail validation rather than silently
replacing the study data. Raw files are under ignored data/external/sfo.

Two codebooks were inspected through extracted text, especially page7 rating definitions
and the RUNID/weight descriptions. No claim of independent image/layout inspection is made.

## Annual experiment

The protocol was committed before training in87a8bc8. Nine recorded fits cover logistic,
CatBoost and TabM with seeds42/43/44. Logistic runs are deterministic duplicates, not three
independent experiments. None of the legacy models or synthetic records were used.

The report verifier reloads pinned official data and checks:

- Source preparation matches the frozen audit; year2017 has2,688 valid targets.
- Saved respondent IDs, RUNID groups, weights and labels exactly match the source order.
- Development split IDs match the2016 group split.
- Raw/selected probability metrics and weighted AUROC/NLL/Brier match saved predictions.
- Decision masks, accepted error and review fractions agree with frozen thresholds.
- Conformal quantiles, sets, marginal and per-class coverage agree with calibration/test arrays.
- Aggregate means/seed SD and500-resample group-bootstrap intervals regenerate correctly.

**449 scalar/identity checks pass.** These are internal consistency checks, not evidence
of respondent independence, a complete survey-design inference or future-year performance.
The weighting and nonresponse limitations are retained in the [report](REPORT.zh-CN.md).

## Code and document checks

The full local repository suite passed233 tests (one existing Starlette/httpx deprecation
warning). Tests cover source coding, target-label exclusion, RUNID separation, train-only
statistics, test-label invariance of calibration choices, report tampering, synthetic
mechanisms, paired test cohorts, output non-overwrite and source-validation failures.

Ruff checks and formatting pass. Documentation links and headline numerical values in both
READMEs are checked against generated controlled-study and annual-study tables.

## Synthetic track

The separate suite has9,500 unique fictional IDs and18,500 rows including paired missingness
variants. All10 CSV and10 mechanism-JSON hashes were checked against its manifest. The
extra oracle probability is excluded by the feature allowlist. No source data or LLM labels
are used. It is not a real-data-trained generator and not external validation.

## Publication and presentation

No public GitHub push was performed. The old main branch remains untouched; code and
aggregate results are local research work. Raw respondents, IDs and per-record predictions
are excluded from git. Plots were generated and their numerical inputs verified, but visual
inspection in an image-capable client remains a separate step before public release.
