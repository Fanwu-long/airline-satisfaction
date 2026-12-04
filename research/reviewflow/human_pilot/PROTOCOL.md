# Human review pilot protocol

Status: written before data collection. No reviewer measurements are included yet.

This is a controlled labelling exercise, not a real customer-service queue.

## Sample

- Source: the 399 official test messages held back by tau 0.685, not the full 3,080. The full split is mostly automatic and would disconnect the exercise from the review queue.
- Draw: sort by confidence ascending, then `test-00000` style ID ascending. Split into four equal confidence strata and take 50 from each with seed `20260214`.
- Size: 200 messages. Commit the selected IDs to `research/reviewflow/human_pilot/sample_ids.json` before collecting labels.
- Reviewers see the message, top-label, confidence and full label set. They do not see the true label.

## Reviewers and actions

Three reviewers, numbered R1–R3, each receive the same 200 messages in the same order. Allowed actions are `approve`, `correct` within the label set, and `unable`. Record the anonymous reviewer, action, final label and timestamp. Do not commit message text or personal names.

## Metrics

| Metric | Definition |
|---|---|
| Correction rate | `corrected / reviewed`, where `reviewed = approved + corrected` and excludes `unable` |
| Unable rate | `unable / (reviewed + unable)` |
| Median decision time | `decided_at - shown_at` when both timestamps exist. Otherwise use adjacent review events, including interface time and pauses; gaps over 5 minutes are listed separately and excluded |
| Queue agreement | `approved / reviewed`; not model accuracy |
| Reviewer agreement | Pairwise agreement and Fleiss' kappa across R1-R3, plus disagreements grouped by the four confidence strata |

The pending-backlog curve can be replayed from events without reviewers. It is separate from human accuracy.

This protocol is not edited after data collection starts. Results go in `REPORT.md`; commits contain anonymous aggregates only, not message text, names or raw per-person records.

## Not inferred

No accuracy on the full dataset, return on investment, staffing saving, urgency detection, or transfer to another domain. A perfect-reviewer calculation remains an upper bound, not a substitute for this pilot.
