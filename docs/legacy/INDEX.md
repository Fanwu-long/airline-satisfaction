# Competition-era material

The independent research work starts at the repository root and in
[the study directory](../../research/experience_reliability/README.md).
The material below is historical and must not be silently mixed with the new evidence.

- Pre-research public snapshot: commit a39253c; [English snapshot](README.md), [Chinese snapshot](README.zh-CN.md).
- The airline-satisfaction CLI and api.main source are retained with explicit optional extras,
  not default research entry points. Install `.[legacy,api]` before using them. The old
  model binaries are absent from the current tree but remain in historical commits/tags.
- The legacy notebook is retained without execution outputs and with aggregate-only source
  previews. It requires `.[legacy,notebooks]` and separately obtained source data.
- The old model predicts satisfied=1 from 21 fields. Research predicts neutral OR
  dissatisfied=1 from 22 source fields plus explicit missingness features. The two
  targets/interfaces must not be interchanged.
- Old leaderboard scores are not research validation scores. Public OOF components,
  teacher and target-rate maps are excluded from the independent experiments.
- Survey collection provenance and the historical label Invistico were not independently
  established. Text asserting source independence or leakage freedom is not evidence of
  absence of duplicate rows, generator contamination, or nested-stacking selection bias.
- The source train/test labels were used by the old teacher. New branch experiments do
  not load it, but the data are not historically unexposed external validation.

The history is retained for reproducibility, not deleted to create an artificial origin story.
