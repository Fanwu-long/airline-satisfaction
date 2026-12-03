# Contributing

Contributions are welcome to this offline passenger-experience reliability research project.
These repository-root instructions apply to human and automated contributions throughout
the repository. They describe review expectations, not a promise of ongoing service,
response times, production support, or automatic acceptance of a contribution.

## Start with the research contract

Use the root [research overview](<README.md>) and [research usage](<docs/RESEARCH_USAGE.md>)
as the default entry points. The distribution name remains `airline-satisfaction` for
compatibility; `experience-reliability` and `python -m airline_satisfaction` both open the
research CLI. Historical competition commands, models, scores and labels are not evidence
for it. See the [legacy boundary](<docs/legacy/INDEX.md>).

Read the applicable protocol **before** changing data handling, models, evaluation or results:

- [Controlled missingness protocol](<research/experience_reliability/CONTROLLED_V2.md>)
  and [frozen configuration](<research/experience_reliability/controlled_v2.json>).
- [Official SFO annual-transfer protocol](<research/sfo_transfer/PROTOCOL.md>)
  and [configuration](<research/sfo_transfer/protocol.json>).
- [Synthetic mechanism specification](<research/synthetic_mechanisms/README.md>)
  and [suite manifest](<research/synthetic_mechanisms/suite_manifest.json>).
- [Exploratory pilot protocol](<research/experience_reliability/PROTOCOL.md>) only when
  reproducing that historical experiment; do not relabel it as the controlled follow-up.

A contribution guide does not amend a frozen protocol. Propose a versioned, explicitly
reviewed follow-up instead of silently changing the assumptions of a completed run.

## Development setup and checks

The authoritative Python requirement and available extras are in [project metadata](<pyproject.toml>).
Use that file and the [current CI configuration](<.github/workflows/ci.yml>) rather than
assuming that an interpreter or GPU combination is supported. Declared requirements,
versions exercised by CI, and a particular frozen run environment are different things.

```bash
python -m venv .venv
# Activate the environment for your shell, then:
python -m pip install -e ".[dev]"  # base research checks; install all extras for the full suite
experience-reliability --help
python -m airline_satisfaction inspect-quality --input examples/reliability_inputs.csv
```

The controlled study, its CPU smoke, and the SFO study need `.[research]` (PyTorch and
TabM). Install a hardware-compatible PyTorch build first (use the CPU build for CPU checks),
then install `.[research,dev,legacy,api]` for the full test suite. From the repository root, use
`experience-reliability study --smoke --device cpu --out artifacts/my_smoke` with a new
output directory. See [research usage](<docs/RESEARCH_USAGE.md>) for data and full-run steps.
Prefer small fictional fixtures; tests must not require private survey rows.

Run applicable lint, formatting and tests from the CI configuration. Report commands,
environment, outcomes and skips in the PR. A local smoke run is not a full study, visual
review or hosted CI result.

## Scientific changes

- Keep model-fit, tuning, probability-calibration, conformal-calibration and test partitions
  separate. Fit preprocessing on model-fit data only. Follow the protocol for model
  selection, calibrator fitting/selection, confidence thresholds and conformal quantiles.
- **Never retune based on test results.** Do not choose a seed, model, feature set,
  calibration method, threshold or missingness scenario to improve the reported holdout.
  After test inspection, a new idea is exploratory until evaluated under a separately
  reviewed protocol and an appropriate new evaluation design. Do not call the old test fresh.
- Keep controlled airline data, official SFO annual data and synthetic mechanisms separate.
  Their labels and populations differ. Do not use competition teachers, public out-of-fold
  predictions or legacy weights. Test labels are for final evaluation only.
- Preserve all prespecified arms, seeds and scenarios, including negative results. Report
  actual acceptance and review burden; accepted error is undefined when nothing is accepted.
  Retrospective test-confidence rankings are diagnostics, not frozen deployment cutoffs.
- Record the protocol/configuration, code revision, environment, seeds, source/split hashes
  and verification scope. Link reviewed aggregate results and relevant QA in the
  [evidence map](<docs/EVIDENCE_MAP.md>). Use a new run directory; do not replace frozen
  evidence in place. Separate an implementation correction from a change in conclusions.

## Data, privacy and rights

Use anonymized aggregate diagnostics or hand-written fictional examples in issues and PRs.
Do not upload experimental raw data, real survey rows, respondent/survey IDs (including
RUNID values or row-level ID hashes), free text, private partition manifests, per-person
predictions, credentials, proxy secrets or downloaded model bundles. Removing names does
not make a real questionnaire safe to publish. Review logs and screenshots before sharing.

Repository code licensing does not license third-party data, attachments or weights.
Document the source, version/hash, applicable license and permission to redistribute
before proposing a new dependency, dataset or pretrained asset. The airline source has
unresolved provenance/redistribution terms; official SFO metadata declares PDDL 1.0, not
CC0, and attachments retain their applicable terms. See [data provenance](<data/README.md>)
and [security guidance](<SECURITY.md>).

## Issues and pull requests

- On GitHub, search existing issues, then choose **Issues → New issue**. Use
  [Bug report](<.github/ISSUE_TEMPLATE/bug_report.yml>) for implementation failures or
  [Research question](<.github/ISSUE_TEMPLATE/research_question.yml>) for interpretation,
  protocol proposals or evidence limitations.
- Include a commit/version, affected track, expected versus observed behavior, sanitized
  reproduction and relevant aggregate evidence. Do not attach a raw dataset to explain a bug.
- Report vulnerabilities or accidental data exposure privately as described in
  [the security policy](<SECURITY.md>), not in a public bug report.
- Keep PRs focused and use the [pull request template](<.github/PULL_REQUEST_TEMPLATE.md>).
  State whether protocol, environment, results or only presentation changed. Add applicable
  regression tests and explain any checks not run.
- Dependency upgrades are manual. Both upgrades and regenerated results require explicit
  maintainer review; passing checks do not authorize a merge or a frozen rerun. See the
  [maintenance and release policy](<MAINTENANCE.md>).
