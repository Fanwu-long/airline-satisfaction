# Changelog

## Unreleased — ReviewFlow local prototype

Not a replacement for the published v2.0.0 research release. The prototype branch adds a
model-agnostic routing desk and a frozen BANKING77 measurement.

- Local workbench for imported multiclass scores: frozen threshold, finite review capacity,
  pending backlog, approve/correct/unable, and CSV/JSON export. Binds to 127.0.0.1 only.
- Pre-registered TF-IDF baseline on BANKING77. Official test split: 87.05% coverage at 4.18%
  accepted error as a point estimate for a 5% target chosen on a held-out policy split; its exact Wilson upper bound is 5.003%, while the rounded stored bound displays 5.00%. Reviewing all 399 held-back messages leaves 3.64% residual error under a perfect-review assumption. Separately, a 20% low-confidence review budget covers
  83.99% of model errors. No time-saved, urgency or human-performance claim.
- Earlier survey research stays in [docs/RESEARCH.md](docs/RESEARCH.md).

## 2.0.0 — 2026-12-03

This release shifts the project from the historical competition demo to offline
passenger-experience reliability research.

### Breaking changes and migration

- The distribution is still `airline-satisfaction`. Use `experience-reliability` or
  `python -m airline_satisfaction` for the research CLI. The named `airline-satisfaction`
  command continues to select the legacy competition CLI explicitly.
- The legacy competition target (`satisfied=1`) is not the controlled study's
  target (`neutral or dissatisfied=1`). The SFO study instead estimates a low overall
  airport rating. Do not reuse legacy inputs, model bundles, calibrators or scores as
  validation for the research tracks.
- Legacy CLI and demo API source remain for reference with optional `legacy`, `api` and
  `notebooks` extras. The current tree no longer tracks the old model bundle or executed
  notebook data rows. The [legacy index](<docs/legacy/INDEX.md>) provides historical context;
  the existing repository history and published `v1.0.0` tag are to be preserved.

### Research and tooling

- The [research workflow](<docs/RESEARCH_USAGE.md>) starts with a model-free input-quality
  example. It exposes a controlled missingness study, a separate official SFO annual-transfer
  study, and a fictional mechanism suite. The [evidence map](<docs/EVIDENCE_MAP.md>) links
  their limits and aggregate evidence. These studies do not validate the legacy model or
  establish deployment performance.
- [Package metadata](<pyproject.toml>) declares Python `>=3.10,<3.15`. TabM/PyTorch research
  dependencies are opt-in via `.[research]`, including for the CPU study smoke.
- The [Dockerfile](<Dockerfile>) targets the model-free research CLI rather than the old API.
  The [CI workflow](<.github/workflows/ci.yml>) configures repository checks; neither file
  alone establishes a successful hosted or container run.
- Added [maintenance](<MAINTENANCE.md>), [contribution](<CONTRIBUTING.md>) and
  [private reporting guidance](<SECURITY.md>) plus issue and pull-request forms.