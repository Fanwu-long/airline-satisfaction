# Maintenance and release policy

This is an offline research repository. Work is reviewed as capacity permits; there is
no promise of continuous monitoring, scheduled runs, production support or response times.
Start with the [research usage guide](<docs/RESEARCH_USAGE.md>) and
[contribution guidelines](<CONTRIBUTING.md>).

## Triage issues

On GitHub, choose **Issues → New issue**. Use the
[bug form](<.github/ISSUE_TEMPLATE/bug_report.yml>) for implementation problems and the
[research form](<.github/ISSUE_TEMPLATE/research_question.yml>) for evidence, limitations
or protocol proposals. Route vulnerabilities and suspected disclosure to the
[private reporting instructions](<SECURITY.md>), without copying sensitive material.

Identify the affected commit/version and track. Reproduce with fictional inputs or safe
aggregates; request missing environment and commands before drawing conclusions. Prioritize
data exposure, leakage and incorrect or unreproducible results. Record the outcome with a
fix/review reference or a clear limitation rather than promising a response or a rerun.

## Protect protocol and evidence

- Keep the [controlled airline study](<research/experience_reliability/CONTROLLED_V2.md>),
  [official SFO annual study](<research/sfo_transfer/PROTOCOL.md>) and
  [synthetic suite](<research/synthetic_mechanisms/README.md>) separate. Their outcomes and
  populations differ; no legacy teachers, weights or competition evidence belong in them.
- Do not silently edit a frozen protocol. Preserve model-fit, tuning, probability-calibration,
  conformal-calibration and test boundaries. Fit preprocessing on model-fit data only. For
  SFO, development uses only the 2016 RUNID-separated groups; 2017 is the final annual test.
- **Never retune from test results.** A repair is not permission to select a better seed,
  model, threshold or scenario. A test-motivated proposal is post-hoc and needs a versioned,
  reviewed protocol and a new evaluation design. The old holdout is no longer unseen.
- Use a new run directory. Record the code revision, protocol/config, sources and file hashes,
  split recipe/hashes, seeds, exact dependencies, interpreter, hardware and commands. Preserve
  the original run and its conclusions; label corrections and link the affected claims, tests
  and reviewed before/after aggregates. Retain negative results and distinguish smoke tests,
  numerical consistency checks and full reruns.
- Trace changed claims through the [evidence map](<docs/EVIDENCE_MAP.md>) to the aggregate
  reports and QA records: [controlled report](<research/experience_reliability/controlled_results/REPORT.zh-CN.md>)
  and [QA](<research/experience_reliability/controlled_results/QA.md>);
  [SFO report](<research/sfo_transfer/results/REPORT.zh-CN.md>) and
  [QA](<research/sfo_transfer/results/QA.md>). Report the scope and limits of each check.

## Keep inputs private and verify rights

Do not attach raw experimental data, real survey rows, respondent IDs (including RUNID or
hashed row IDs), private split manifests, per-person predictions or downloaded weights to a
PR or issue. Keep full run artifacts local and ignored. Publish reviewed aggregates and
figures, data-free protocols and safe provenance (such as source-file hashes). Check diffs,
notebook outputs and release contents; ignore rules do not protect already tracked files.

The [MIT code license](<LICENSE>) does not grant redistribution rights to third-party data,
weights, attachments or dependencies. Check source, version/hash, license and permission.
The [airline survey terms](<data/README.md>) remain unresolved. The
[SFO source manifest](<research/sfo_transfer/source_manifest.json>) records that the official
metadata declares PDDL 1.0 for the surveys, not CC0. Attachments retain their applicable terms.

## Review dependency upgrades manually

Open small, explicit upgrade PRs. Review release notes, Python/platform compatibility,
license changes and applicable tests before merging. Use the current
[project metadata](<pyproject.toml>) and [CI workflow](<.github/workflows/ci.yml>) to check
declared requirements versus configured checks. No scheduled dependency updates or auto-merge
are required by this policy. A dependency update is not approval to change a frozen protocol,
replace results, or edit an old run's environment record.

## Release checklist

Record the exact revision, commands, environment and outcomes; note what was not run.

- [ ] Verify the intended repository is `Fanwu-long/airline-satisfaction` and retain its
  history. Confirm the public `v1.0.0` tag's existing target separately from historical
  commit `a39253c`; do not recreate, move or overwrite the published tag.
- [ ] Match the candidate version in [project metadata](<pyproject.toml>), the
  [package version](<src/airline_satisfaction/__init__.py>), the installed distribution
  metadata (`importlib.metadata.version("airline-satisfaction")`) and the
  [changelog](<CHANGELOG.md>). Check plain install, both research entry points and the
  model-free example. Check optional extras separately when relevant.
- [ ] Review the final diff, tracked tree, notebooks and release/build contents for data,
  IDs, secrets, predictions, downloaded weights and redistribution rights. Verify legacy
  bundles are absent and [legacy interfaces](<docs/legacy/INDEX.md>) are clearly optional.
- [ ] Review frozen configs, changed claims and linked QA. Run applicable tests, lint,
  packaging and smoke checks on the final revision. Distinguish local checks from actual
  hosted CI, container or browser checks; configuration alone does not prove a run passed.
- [ ] Check relative links, issue forms and the availability of private vulnerability
  reporting. Review public reports/figures in a browser or record that this was not done.
- [ ] Confirm authorization and the intended revision before publication. Leave the
  changelog unreleased until publication; then record the actual date and tag. Do not imply
  a package-index upload or hosted deployment unless it happened.
