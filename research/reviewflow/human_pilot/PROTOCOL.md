# Human review pilot protocol

Status: written before data collection. No reviewer measurements are included yet.

This is a controlled labelling exercise, not a real customer-service queue.

## Sample

- Source: the official BANKING77 test split, using the files pinned by `research/reviewflow/banking77_sources.json`.
- Size: 200 messages.
- Seed: `20260214`.
- The selected IDs must be committed before labels are collected.
- Reviewers see the message, top-label, confidence and full label set. They do not see the true label.

## Reviewers and actions

Three reviewers, numbered R1–R3, each receive the same 200 messages in the same order. Allowed actions are `approve`, `correct` within the label set, and `unable`. Record the anonymous reviewer, action, final label and timestamp. Do not commit message text or personal names.

## Metrics

| Metric | Definition |
|---|---|
| Correction rate | `corrected / reviewed`, on the selected queue only |
| Unable rate | `unable / (reviewed + unable)` |
| Median decision time | Difference between adjacent event timestamps; includes reading and interface time |
| Queue agreement | `approved / reviewed`; not model accuracy |

The pending-backlog curve can be replayed from events without reviewers. It is separate from human accuracy.

## Not inferred

No accuracy on the full dataset, return on investment, staffing saving, urgency detection, or transfer to another domain. A perfect-reviewer calculation remains an upper bound, not a substitute for this pilot.
