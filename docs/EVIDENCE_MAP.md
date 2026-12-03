# Evidence map

A story is useful only if each step can be checked.

| Question | Evidence | What it does not establish |
|---|---|---|
| Does a strong score survive missing inputs? | [First pilot](../research/experience_reliability/results/REPORT.zh-CN.md), three seeds and simulated masks | Real nonresponse, external validity |
| Was the apparent TabM gap architectural? | [Post-hoc diagnostic](../research/experience_reliability/POSTHOC_DIAGNOSTIC.md), fixed CatBoost seed42, train-median filling | Confirmatory evidence or a universally better model |
| Does augmentation help with shared preprocessing? | [Controlled v2 protocol](../research/experience_reliability/CONTROLLED_V2.md) and [frozen config](../research/experience_reliability/controlled_v2.json) | Isolated effect of the median vs missing indicators; those are changed jointly |
| Does a gate improve decisions, not merely reject more? | Controlled per-record policies, matched-count confidence diagnostic and review-cost sensitivity | Learned OOD detection, real staff efficiency, selective-risk guarantee |
| Does official annual data reproduce the reliability claim? | [SFO2016→2017 task](../research/sfo_transfer/results/REPORT.zh-CN.md), [verified sources](../research/sfo_transfer/source_manifest.json) | It is a different airport-rating target, not a test of the old airline model or a future guarantee |
| Can missingness mechanisms be controlled without inventing real people? | [Explicit synthetic suite](../research/synthetic_mechanisms/README.md) | Synthetic data are not external evidence, real respondents or a learned data generator |
| Are data and historical claims being carried forward? | [Legacy index](legacy/INDEX.md) | Old competition scores do not become independent research results |

## Reading order

1. The root README for the research question and current result.
2. The controlled report and local evidence explorer for the trade-off.
3. The frozen protocol/config to see what was fixed before evaluation.
4. The first pilot and post-hoc diagnostic to understand why the control was needed.

The hypotheses are practical: more missing answers can produce confident mistakes; common
preprocessing can remove apparent architectural gains; augmentation can help at a clean-data
cost; a simple input gate can be too expensive. None is assumed true in every setting.
