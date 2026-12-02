# Examples

## Independent study: inspect questionnaire quality without a model

The six records in [reliability_inputs.csv](reliability_inputs.csv) are hand-written
examples, not Kaggle records or evidence of model performance.

```bash
python -m airline_satisfaction.research.cli inspect-quality --input examples/reliability_inputs.csv
```

| Example | Expected action | Meaning |
|---|---|---|
| complete | eligible_for_research_scoring | An input rule passed, not a validated prediction |
| two-unanswered | eligible_for_research_scoring | At most two service ratings are missing |
| digital-outage | review_or_recollect | Too few observed ratings for the declared envelope |
| answer-already-known | use_observed_answer | Never replace an available overall answer with an estimate |
| not-applicable-zero | eligible_for_research_scoring | Zero is observed, not automatically missing |
| invalid-rating | review_or_recollect | Rating outside declared schema |

This tool does not load a model, issue a probability, or claim an out-of-distribution
or accuracy guarantee. It checks the declared rating schema and completeness envelope;
it is not a full production input validator. See the [controlled protocol](../research/experience_reliability/CONTROLLED_V2.md).

## Legacy model demo

[sample_passengers.csv](sample_passengers.csv), api.main and artifacts/model belong to
the historical competition system. Their 21-column contract and positive label=satisfied
differ from the research task. For historical usage see [legacy scope](../docs/legacy/INDEX.md)
and [legacy API docs](../docs/api.md). Do not use this model to demonstrate the new study's
calibrated review policy.
