# From a score to a decision boundary

## Project question

A partially answered passenger-experience questionnaire has no usable overall-satisfaction
answer. Should an analyst use a model's estimate, request clarification, or send the record
to review? The project studies that boundary, not which model has the most impressive name.

If an overall answer is present, use it. Model-inferred answers must not be reported as
observed survey responses. The target combines neutral and dissatisfied respondents, so
this study cannot identify pure dissatisfaction or recommend causal service changes.

## The evidence chain

1. **A clean-data score is not an operating specification.** A small CatBoost model achieves
   high AUROC on this questionnaire. That says little about incomplete inputs.
2. **The first failure looked like a model-family result.** TabM appeared much more resilient
   when ratings were removed. But the pipelines handled missing values differently.
3. **A cheap diagnostic changed the explanation.** Adding train-median filling to CatBoost
   recovered much of the apparent gap. This was post-hoc, not a confirmatory experiment.
4. **Control the confound before claiming progress.** Four prespecified arms now share
   imputation and missingness indicators. Training with missing answers is varied within
   each model family. Every arm uses the same held-out records, masks and reporting rules.
5. **Decisions have a denominator and a cost.** A policy can reduce accepted error by
   rejecting almost everyone. We report actual acceptance, errors per thousand records,
   reviews and assumed cost, alongside matched-acceptance diagnostic comparators.
6. **The remaining gap is validation, not branding.** Same-source simulated missingness is
   not real nonresponse, external validation or evidence of business value.

## What would count as a useful result?

- A controlled augmentation result with its clean-data cost shown, including no improvement.
- A gate that improves a prespecified error/review trade-off, not just conditional accuracy.
- Clear input reasons for review, such as missing service ratings, rather than an opaque
  probability interpreted as a guarantee.
- Reproducible negative results and a documented independent-validation plan.

There is no new classifier, new conformal theorem, certified out-of-distribution detector,
or established state-of-the-art result here. The work connects known methods to an explicit
failure mode and makes the decision trade-off inspectable.

## What the controlled result actually says

Shared preprocessing removes the original unfair comparison. On the v2 same-source
holdout, missingness augmentation improves 30%-missing NLL for both CatBoost
(0.24971 to 0.16818) and TabM (0.25520 to 0.15657), at a small complete-input penalty.
It is not a free accuracy upgrade or a universal architecture ranking.

The simple quality gate is a negative result. With augmented TabM and 30% missingness,
it retains about14.24% of records, versus85.77% for the frozen confidence policy.
Its lower accepted error does not beat the retrospective confidence ranking at the
same accepted count. At hypothetical review cost0.05, its cost/record0.04496 exceeds
the confidence policy's0.02613. If every input in a scenario is reviewed, accepted
error is NA and review burden is100%, not a claim of recovered model reliability.

The practical lesson is to separate input diagnostics from automatic-decision policy.
The project makes those choices inspectable; it does not certify one gate for deployment.
See the [controlled report](../research/experience_reliability/controlled_results/REPORT.zh-CN.md)
and [offline evidence](../research/experience_reliability/controlled_results/evidence.html).

## Official annual data add a different failure mode

The official SFO2016/2017 surveys and codebooks are now acquired. They define airport
experience, not the old airline label, so we built a separate low-overall-rating task.
Training and calibration use2016 RUNID-separated batches;2017 is held out. Fixed-model
AUROC is about0.906–0.911, not directly comparable to the earlier task's0.994.

The more important result is class-conditional: CatBoost LAC coverage is90.29% overall
but63.35% for low ratings; TabM is91.01% overall but68.40% for low ratings. The prespecified
non-random APS variant returns both labels for every record. Its100% coverage carries
no useful singleton decision. No test-driven algorithm swap is used to improve the story.
See [annual results](../research/sfo_transfer/results/REPORT.zh-CN.md) and
[official provenance](../research/sfo_transfer/source_manifest.json).

A separate [mechanistic synthetic suite](../research/synthetic_mechanisms/README.md) supports
controlled MCAR/MAR/MNAR tests. Those records are fictional and not trained from source
passengers; they never enter the official annual validation.

## Where the story must stop

The source survey has unresolved collection provenance and redistribution terms. A legacy
competition teacher historically used its labels. The new study never loads those weights,
but must not advertise historically unexposed or cross-airline validation of that source.
Official SFO data now support a separate annual task, not deployment validation: only two
historical years, incomplete survey-design information and excluded unanswered targets remain.
Human review is idealised in cost calculations; no staff time, currency or actual error
correction has been measured.
