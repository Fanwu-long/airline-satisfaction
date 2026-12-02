![Passenger Experience Reliability](reports/figures/research_header.svg)

# Passenger Experience Reliability

**When should an incomplete questionnaire stop being an automatic prediction?**

A controlled study of missing answers, probability calibration and the cost of sending
records to review. The task is deliberately narrow: estimate **neutral or dissatisfied**
when the overall answer is unavailable but some post-flight service ratings are present.
If the overall answer exists, use it instead. An inferred label is never an observed answer.

[中文](README.zh-CN.md) · [Research story](docs/RESEARCH_STORY.md) ·
[Controlled protocol](research/experience_reliability/CONTROLLED_V2.md) ·
[Evidence explorer](research/experience_reliability/controlled_results/evidence.html)

> Local research branch, not a production service or a published SOTA result.
> Repository/package names remain for compatibility. The competition release is
> retained in [legacy notes](docs/legacy/INDEX.md), not used as validation for this study.

## The result that changed the project

The first pilot achieved about **0.994 AUROC** on complete questionnaires. Under a
simulated three-question outage, the original CatBoost pipeline still accepted **99.81%**
of records automatically, but **56.02% of those accepted predictions were wrong**.

TabM initially looked more robust. A post-hoc check showed that train-median filling
closed much of that gap in CatBoost. The apparent model-family story had a preprocessing
confound. Instead of promoting a winner, we ran a controlled follow-up.

The evidence is separated:
[exploratory pilot](research/experience_reliability/results/REPORT.zh-CN.md),
[post-hoc diagnostic](research/experience_reliability/POSTHOC_DIAGNOSTIC.md), and
[protocol frozen before the follow-up](research/experience_reliability/CONTROLLED_V2.md).

## Controlled follow-up: improvement has a price

Both models receive the same train-only median imputation and 14 missingness indicators.
Each uses two training views per record: two clean copies, or clean plus a 15%-masked copy.
Four arms × three seeds are evaluated on the same **20,000 same-source records not used
by the first pilot**. Development, probability-calibration and conformal-calibration sets
remain separate. No competition rows, old teacher, external OOF or pretrained artifacts.

| Pipeline | Complete NLL ↓ | 30% missing NLL ↓ |
|---|---:|---:|
| CatBoost, plain | 0.09976 | 0.24971 |
| CatBoost, missingness-augmented | 0.10758 | 0.16818 |
| TabM, plain | 0.09542 | 0.25520 |
| TabM, missingness-augmented | 0.09674 | 0.15657 |

Means of three training seeds on one fixed split. Augmentation helps the simulated
missingness cases, with a small complete-data penalty. These are fixed small configurations,
not the best achievable version of either method. Seed variation is not multi-dataset evidence.

## An interpretable gate is not automatically a good policy

We tested a prespecified rule: at least 12 of 14 service ratings must be observed, and the
prediction must pass a tune-fitted confidence cutoff. The rule is inspectable, but costly.
For augmented TabM under 30% missingness:

| Policy | Automatically accepted | Error among accepted |
|---|---:|---:|
| Frozen confidence cutoff | 85.77% | 2.22% |
| Quality rule + confidence | 14.24% | 1.46% |
| Confidence at the same accepted count* | 14.24% | 0.012% |

*The matched-count row is a retrospective test-confidence-ranking diagnostic, not a
fixed deployment threshold. It is not used to tune the rule.*

Under an illustrative review cost of 0.05 relative to an automatic error cost of 1,
the joint rule costs **0.04496 per record**, versus **0.02613** for confidence alone.
Review is assumed perfect; these are not measured staffing costs or business returns.
When all three digital-service answers are missing, the gate reviews everything by
construction: **100% review, accepted error NA—not zero**.

That negative result matters. Input quality, model robustness and automatic-decision
policy are different components; none should be used as a proxy for the others.

## Try the input check—no model or dataset required

```bash
pip install -e .
python -m airline_satisfaction.research.cli inspect-quality --input examples/reliability_inputs.csv
```

The hand-written examples cover complete records, missing answers, a digital-service
outage, an already available overall answer, not-applicable zero and an invalid rating.
The command reports reasons and loads **no prediction model**. Passing an input rule means
only eligibility for research scoring, not certified reliability. See [examples](examples/README.md).

## Reproduce the study

```bash
# Install a hardware-compatible PyTorch build first, then:
pip install -e ".[research,dev,api]"
python -m airline_satisfaction.research.cli study --smoke --out artifacts/my_smoke
python -m airline_satisfaction.research.cli study --out artifacts/my_controlled_run
python -m airline_satisfaction.research.cli report --run artifacts/my_controlled_run --out reports/my_report
```

The study expects the source survey in data/original. It does not require competition
participation or a leaderboard submission. Source hashes are checked, raw rows and predictions
stay ignored, and completed runs are not silently overwritten. See [usage](docs/RESEARCH_USAGE.md).

Open the generated evidence.html locally to inspect actual acceptance, errors per thousand,
review load and cost assumptions. It is a self-contained **report of completed experiments**,
not an inference app. The browser does not send survey data to a service.

## Literature and implementation

| Role | Reference | Scope in this project |
|---|---|---|
| Strong tree baseline | [CatBoost, NeurIPS 2018](https://arxiv.org/abs/1706.09516) | Native categories; no competition-specific encodings |
| Neural comparison | [TabM, ICLR 2025](https://arxiv.org/abs/2410.24210) | Official package, ordinary small TabM; not TabM† or a full paper-budget reproduction |
| Calibration | [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) | Temperature on binary logits, alongside sigmoid/isotonic/identity |
| Prediction sets | [Romano et al., NeurIPS 2020](https://arxiv.org/abs/2006.02544) | LAC and an explicitly documented non-random inclusive-score APS variant |

This work does not introduce a new classifier or conformal guarantee. Its contribution
at this stage is the controlled failure analysis, reproducible comparisons and explicit
decision accounting. A conformal set's marginal coverage is not accepted accuracy or
coverage for every subgroup; the simulated shifts break the exchangeability premise.

## Read the evidence

- [Controlled study and decision report](research/experience_reliability/controlled_results/REPORT.zh-CN.md)
- [Offline evidence explorer](research/experience_reliability/controlled_results/evidence.html)
- [Evidence map](docs/EVIDENCE_MAP.md) and [Chinese narrative](docs/RESEARCH_STORY.zh-CN.md)
- [Frozen protocol](research/experience_reliability/CONTROLLED_V2.md) / [config](research/experience_reliability/controlled_v2.json)
- [First pilot](research/experience_reliability/results/REPORT.zh-CN.md) / [post-hoc check](research/experience_reliability/POSTHOC_DIAGNOSTIC.md)
- [External-data access audit](research/experience_reliability/EXTERNAL_DATA_AUDIT.md)
- [Legacy competition scope](docs/legacy/INDEX.md)

## Where the evidence stops

The survey's collection institution, dates and airline identity are not independently
verified. The new holdout is new to the pilot, not a different population; a legacy teacher
historically used labels from the same source, although its weights are never loaded here.
Missingness is simulated. Human review time, accuracy and monetary cost have not been measured.

Official SFO yearly airport surveys are an external-data candidate, not completed validation:
the catalogue is available but the attempted sample endpoints returned403. Airport experience
also differs from airline satisfaction and requires a separate target definition.

Code is [MIT](LICENSE); data retain their own terms. No causal service-improvement, real
business return, cross-airline generalisation or SOTA claim is made.
