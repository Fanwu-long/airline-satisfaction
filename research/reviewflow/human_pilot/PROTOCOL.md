# Human review pilot protocol

Status: freeze with tag `pilot-protocol-v1` before data collection.

This is a controlled labelling exercise, not a real customer-service queue.

## Sample

- Source: all 399 official BANKING77 test messages held back by frozen tau 0.685. This covers the review queue; there is no sample draw and no `sample_ids.json`.
- The full 3,080-message test split is not used because most messages are high-confidence automatic decisions and are disconnected from the queue.
- Descriptive bins, if reported, use four contiguous groups after sorting by confidence ascending and ID ascending. They are descriptive only; no between-bin significance test is planned.

## Reviewers and actions

Default assignment is the five-rater block design. Three full raters remain an allowed alternative. Both give every message three independent judgements.

- Three raters: R1-R3 each review all 399 messages in the same block order.
- Five raters: sort IDs, shuffle with `numpy.random.Generator.permutation` from `numpy.random.default_rng(20260214)`, then split into five contiguous groups. Rater `i` reviews groups `(i + j) mod 5` for `j = 0, 1, 2`. Each rater sees about 240 messages.
- Allowed actions: `approve`, `correct` within the label set, and `unable`. Record anonymous rater, action, final label, `shown_at` and `decided_at`.
- Practice uses ten hand-written messages outside the 399. Every rater sees the same ten before the queue, so the 399-item set keeps three judgements per item. Practice is excluded from every metric and from the median time.
- The 399 messages are divided into four blocks. Order inside each block uses seed `20260214` and is shared by all raters. Breaks between blocks are excluded from time.

## Metrics

| Metric | Definition |
|---|---|
| Correction rate | `corrected / reviewed`, where `reviewed = approved + corrected` and excludes `unable` |
| Unable rate | `unable / (reviewed + unable)` |
| Median decision time | `decided_at - shown_at`, recorded by the workbench when the record is shown and submitted. No fallback definition |
| Queue agreement | `approved / reviewed`; not model accuracy |
| Reviewer agreement | Pairwise agreement and Fleiss' kappa on the three actions. Agreement of the corrected label is reported only inside the `correct` subset and is descriptive |

The pending-backlog curve can be replayed from events without reviewers. It is separate from human accuracy.

## Optional high-confidence comparison

Disabled by default. If enabled, take the 2,681 automatic message IDs in sorted order and draw with `numpy.random.default_rng(20260215).choice(indices, size=150, replace=False)`. This uses a different generator seed from the block ordering. Review and report that stratum separately. Do not combine it with the 399 held-back messages or infer a rate for all 3,080 messages.

## Not inferred

No accuracy on the full dataset, return on investment, staffing saving, urgency detection, or transfer to another domain. A perfect-reviewer calculation remains an upper bound, not a substitute for this pilot.

`simulated/` holds a seeded, clearly labelled simulation that exercises these metrics. It is not human review data and must not be reported as such.

This protocol is not edited after data collection starts. Results go in `REPORT.md`; commits contain anonymous aggregates only, not message text, names or raw per-person records.
