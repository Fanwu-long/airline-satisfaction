# Competition journey

This project started on **2026-10-12** as a baseline notebook and finished on
**2026-10-16** with a locked submission. The competition closed on 2026-10-31.

## Timeline

| Date | Milestone | OOF AUC |
| --- | --- | ---: |
| Oct 12 | LightGBM baseline, raw features | 0.95869 |
| Oct 12–13 | EDA, micro-features, target encoding experiments | ~0.9587 |
| Oct 14 | Original-data lookups (T1) | 0.95967 |
| Oct 14 | CatBoost + flight-distance categorical (T2) | 0.96025 |
| Oct 14 | Original-only teacher (T3) | 0.96067 |
| Oct 15 | Public OOF library + nested logit stack (G4) | **0.96218** |
| Oct 15 | RealMLP, two-view, contrastive ranker, pseudo-label gates | rejected |
| Oct 16 | Submission locked: G4 | **LB 0.96188 / 0.96238** |

## What the gates looked like

Every candidate had to pass:

1. **Gate B0** — does the auxiliary signal exist? (e.g. contrastive AUC ≥ 0.55)
2. **Gate A** — is the model diverse? (`corr < 0.995` with the incumbent)
3. **Gate B** — does it improve the stack? (OOF Δ > 0 and at least 4/5 folds up)

This prevented a classic Kaggle failure mode: adding a strong-but-redundant model,
improving the public LB by noise, and losing private score.

## Rejected ideas (and why they are interesting)

* **Two-view disagreement head** — the intuition (service ratings vs. flight context)
  was sound, but the head was 0.985 correlated with the incumbent and lost 4/5 folds.
* **Contrastive ranker** — learned a real signal (B0 AUC 0.78) but its predictions
  were orthogonal to the target in a way that hurt the stack.
* **Pseudo-labelling** — the unlabelled test rows added no information beyond the
  teacher.
* **GPU RealMLP** — a 3-layer MLP with embeddings reached 0.9591, but was too close to
  T3 (corr 0.9965) and triggered the B0 kill.

## Lessons

1. **External data is a feature-engineering problem, not a concatenation problem.**
   Row-level concatenation was weaker than per-value rates + a teacher.
2. **Validate the stack, not just the model.** A model with 0.960 solo can be worthless
   if it is 0.999 correlated with the incumbent.
3. **Use the same folds everywhere.** The meta-learner must never see a validation row
   during fitting.
4. **Respect the private split.** The final private score (0.96238) was higher than
   public (0.96188), a sign that the stack was not over-tuned to the public leaderboard.
