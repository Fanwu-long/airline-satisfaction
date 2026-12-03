# Passenger experience reliability

Local branch: research/experience-reliability-v2. Not published to GitHub.
The legacy competition project is preserved; none of its fitted artifacts are reused.

## Reading order

1. [Controlled follow-up report (中文)](controlled_results/REPORT.zh-CN.md)
2. [Offline evidence explorer](controlled_results/evidence.html) — completed experiments, not live inference
3. [Frozen v2 protocol](CONTROLLED_V2.md) and [configuration](controlled_v2.json)
4. [Project story](../../docs/RESEARCH_STORY.zh-CN.md) and [evidence map](../../docs/EVIDENCE_MAP.md)

## What came before

- [Pilot report (中文)](results/REPORT.zh-CN.md)
- [Pilot protocol](PROTOCOL.md) and [configuration](pilot.json)
- [Pilot aggregate results](results/comparison.csv)
- [Post-hoc imputation diagnostic](POSTHOC_DIAGNOSTIC.md) and [numbers](results/posthoc_median.json)
- [Observed pilot environment](environment.txt)

The new controlled holdout is new to the pilot, not a new source or historically untouched
external dataset. The target is neutral OR dissatisfied, not dissatisfaction alone.
Augmentation helps simulated missingness at a complete-data cost; the simple completeness
gate is not automatically cost-effective. Read all arms/scenarios, not a selected winner.

## Remaining evidence gap

[Official-source access history](EXTERNAL_DATA_AUDIT.md) now records successful SFO downloads.
The [separate annual airport task](../sfo_transfer/README.md) uses documented labels and years,
not the old airline target. The [synthetic track](../synthetic_mechanisms/README.md) is explicitly
fictional. Raw records/identifiers/predictions stay ignored. The original survey provenance
remains unresolved; neither annual transfer nor simulation establishes production, causal
service effects or SOTA.
