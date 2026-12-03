# Competition notes

> **Historical competition-era documentation.** This page describes the retained legacy
> pipeline, not the independent reliability study. Its scores, target direction and
> provenance claims must not be transferred to the new study.
> See [research entry](../research/experience_reliability/README.md) and
> [legacy scope notes](legacy/INDEX.md).

The project ran from 2026-10-12 to 2026-10-16; the competition closed on 2026-10-31.

## Timeline

| Date | Milestone | OOF AUC |
| --- | --- | ---: |
| Oct 12 | LightGBM baseline, raw features | 0.95869 |
| Oct 12–13 | EDA, micro-features, target encoding | ~0.9587 |
| Oct 14 | Original-data target rates (T1) | 0.95967 |
| Oct 14 | CatBoost + flight-distance categorical (T2) | 0.96025 |
| Oct 14 | Original-only teacher (T3) | 0.96067 |
| Oct 15 | Public OOF library + nested logit stack (G4) | **0.96218** |
| Oct 15 | RealMLP, two-view, contrastive ranker, pseudo-label tests | rejected |
| Oct 16 | Submission locked: G4 | 0.96188 / 0.96238 |

## Validation gates

Each candidate was checked in order:

1. **Signal** — does the auxiliary target exist? For the contrastive ranker, the
   auxiliary AUC had to exceed 0.55.
2. **Diversity** — is the correlation with the incumbent below the threshold?
3. **Stack gain** — does OOF AUC improve, and does the model win at least four of five
   folds?

The gates prevented strong-but-redundant models from reaching the submission.

## Rejected experiments

* **Two-view disagreement head.** The service/flight split was reasonable, but the
  head correlated 0.985 with the incumbent and lost four of five folds.
* **Contrastive ranker.** The auxiliary signal was real (0.78 AUC), but the stack
  delta was negative.
* **Pseudo-labelling.** Test rows added no information beyond the teacher.
* **GPU RealMLP.** Reached 0.9591, but correlated 0.9965 with T3 and failed the
  diversity gate.

## Operating notes

* Use one fold assignment for every model and for the meta-learner.
* Evaluate candidates on fold-wise deltas, not a single aggregate score.
* Keep the public/private split in mind: the final private score was higher than the
  public score, so the selection did not overfit the public leaderboard.
