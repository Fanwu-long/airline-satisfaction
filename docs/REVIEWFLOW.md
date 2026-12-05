# ReviewFlow: finite review, explicit decisions

[English overview](../README.md) · [中文](REVIEWFLOW.zh-CN.md) · [Protocol](reviewflow/BENCHMARK_PROTOCOL.md) · [Decisions](reviewflow/DECISIONS.md)

A classifier answers "what is this?". An operation also has to answer four other questions:
who looks at the uncertain cases, what happens when nobody is free, which decision came from
a person, and how a later correction can be traced. ReviewFlow is that missing layer. It is
model-agnostic, local, and measured on a public customer-intent task rather than on an
airline-satisfaction contest.

## The operational problem

Customer messages arrive faster than a team can read them. A model can propose an intent for
every message, but three failure modes follow if the score is treated as a decision:

1. **Silent automation.** A low-confidence or tied prediction is routed anyway because the
   queue is full. Capacity exhaustion becomes a reason to trust a weak score.
2. **Unaccountable correction.** A person changes the label, and the original prediction,
   the reviewer and the reason disappear into the same field.
3. **A dashboard without a state machine.** "Confidence 0.62" does not say whether the case
   is waiting, already decided, impossible to judge, or still pending because the day's
   review budget is spent.

ReviewFlow keeps five statuses and never collapses them:

| Status | Meaning |
|---|---|
| `auto_routed` | A uniquely highest class is at or above the frozen threshold, and it was not selected for audit. |
| `review_queued` | A person should see it now. The slot is already consumed. |
| `pending` | It needs review, but the batch budget is exhausted. It is not auto-routed. |
| `reviewed` | A named person approved the suggestion or corrected it to another allowed label. |
| `unable` | A named person could not decide. There is no final label, and the slot is not recycled. |

Exact top-score ties always need a person. Optional random audit of confident cases uses the
same budget. Increasing capacity is an explicit, signed action; it promotes the pending backlog
in stored rank order.

## What the literature actually licenses

The workflow is a product reading of selective prediction, not a claim to have reproduced
every theorem.

| Paper | What it contributes here | What this prototype does not claim |
|---|---|---|
| [Geifman & El-Yaniv, NIPS 2017](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) | Selective prediction: accept only when confidence clears a risk target. | The first baseline is a development-set threshold, not their full finite-sample SGR certificate. |
| [SelectiveNet, ICML 2019](https://proceedings.mlr.press/v97/geifman19a.html) | Prediction and selection can be trained together. | Not implemented. A score-only adapter cannot reproduce that training method. |
| [Mozannar & Sontag, ICML 2020](https://proceedings.mlr.press/v119/mozannar20b.html) | Learning to defer needs expert decisions and expert cost. | BANKING77 has no expert traces, so there is no deferral or human-performance result. |
| [Angelopoulos et al., ICLR 2024](https://iclr.cc/virtual/2024/poster/19529) | Risk can be controlled as an expected quantity, not only as a set-coverage guarantee. | Reported risk here is an empirical accepted-error rate with a Wilson interval, not a conformal certificate. |
| [Casanueva et al., ACL 2020](https://aclanthology.org/2020.nlp4convai-1.5/) | BANKING77: 77 banking intents, CC-BY 4.0. | Intent is not urgency, department, fraud or a banking decision. |

[SetFit (2022)](https://arxiv.org/abs/2209.11055) is a reasonable later text adapter. It is
not bundled or evaluated in this baseline.

## The first measured scenario

BANKING77 is a public, labelled customer-message task: 10,003 training messages and 3,080
official test messages across 77 intents. The official test split is not used to fit the
vectorizer, choose the temperature or choose the threshold. The protocol was written before
that evaluation: [BENCHMARK_PROTOCOL.md](reviewflow/BENCHMARK_PROTOCOL.md).

The model is deliberately small: word and character TF-IDF plus logistic regression, with one
temperature fitted on a held-out calibration split. It is a reproducible baseline, not a
state-of-the-art intent system. The question is whether its scores are good enough to spend a
finite review budget, not whether a larger encoder would score higher.

### 1. A stated risk target survived the untouched test split

On the policy split, the rule was: take the largest automatic-acceptance share whose accepted
error is at most 5%, and break ties toward the higher threshold. That selected **τ = 0.685**.
On the official test split it accepted **87.05%** of messages (2,681 / 3,080) at **4.18%**
accepted error. The 95% Wilson interval is **3.48–5.00%**. Always accepting every message
has a **9.94%** error rate (306 / 3,080).

![Confidence-ordered risk-coverage curve on the frozen BANKING77 test split, with the pre-registered 5% threshold marked](../reports/figures/reviewflow/risk_coverage.png)

A 10% sensitivity target, chosen by the same rule and not used for the primary policy, is
reported separately in the [summary](../research/reviewflow/benchmark_summary.txt). It does
not move the frozen 5% threshold.

### 2. The review budget is not spent at random

Ranking the same test scores by ascending confidence concentrates model errors:

| Review budget | Queue size | Share of all 306 errors captured | Random expectation | Lift | Error rate inside the queue |
|---:|---:|---:|---:|---:|---:|
| 5% | 154 | 33.01% | 5% | 6.60× | 65.58% |
| 10% | 308 | 55.56% | 10% | 5.56× | 55.19% |
| 20% | 616 | 83.99% | 20% | 4.20× | 41.72% |
| 30% | 924 | 92.48% | 30% | 3.08× | 30.63% |

![Lowest-confidence queues capture far more model errors than a same-size random queue](../reports/figures/reviewflow/review_yield.png)

The diamond markers are a **hypothetical perfect reviewer**: if that person fixed every queued
message and nobody else, residual batch error at a 20% budget would be 1.59%. That is an upper
bound computed from ground truth. No human review was measured, so this is not reviewer accuracy or time saved. A [seeded simulation](../research/reviewflow/human_pilot/simulated/REPORT.md) exercises the metric code only and is not reviewer data.

### 3. A fine-tuned transformer baseline under the same protocol

The TF-IDF baseline is not the only measured model. A DistilBERT classifier was fine-tuned on
the same fit split and scored under the same frozen rule: temperature on calibration,
threshold on policy, official test scored once. It reaches **91.56%** test accuracy against
**90.06%** for TF-IDF, accepts **92.24%** automatically at **4.68%** accepted error
(τ = 0.67) and holds back **239** messages instead of 399. Its Wilson upper bound is 5.52%,
so the 5% target is again met by the point estimate only.

![Both baselines under the same protocol: coverage and error capture](../reports/figures/reviewflow/model_comparison.png)

Both results live in separate files; neither overwrites the other, and the review-budget
curves are close enough that queue ordering, not the encoder, is doing the work.

### 4. The probabilities used for routing were checked, not assumed

Temperature scaling does not change the predicted label. Accuracy stays **90.06%**. It does
change whether a threshold means what it says. On the test split, expected calibration error
falls from **0.1751 to 0.0072**, NLL from **0.5411 to 0.3606**, and Brier score from
**0.1991 to 0.1456**. The temperature, **0.57173**, was fit only on the calibration split.

![Reliability diagram before and after one held-out temperature](../reports/figures/reviewflow/calibration.png)

![Published counts for all 3,080 official test messages](../reports/figures/reviewflow/full_test_outcome.png)

## What you can run locally

![ReviewFlow keeps model suggestion, human decision and audit state separate](../reports/figures/reviewflow/workflow.png)

```bash
python -m pip install -e ".[reviewflow]"
python scripts/fetch_banking77.py          # CC-BY 4.0; raw text stays in ignored data/
python -m reviewflow benchmark             # regenerates aggregates; test is not a tuning set
python -m reviewflow serve --model artifacts/reviewflow/benchmark/model
```

The server binds to `127.0.0.1`. Import a CSV of model scores, create the hand-written
fictional demo, or score text with the explicitly configured local artifact. Review a queued
row, add capacity, and export decisions plus the append-only event history. There is no
browser upload of a model file.

The workbench below is a real local session: a hand-written six-message demo, then one
message scored by the trained BANKING77 artifact (77 intents, auto-routed, original
prediction retained).

![Local workbench after creating the fictional score demo](../reports/figures/reviewflow/workbench.png)

![The same workbench after the trusted local model scored one customer message](../reports/figures/reviewflow/workbench-model.png)

## Boundaries

- Local prototype. No authentication, tenant isolation, encryption-at-rest or tamper-proof log.
- Reviewer agreement on a selected queue is not unbiased accuracy.
- One TF-IDF baseline, one in-domain dataset. A stronger model can move the curve.
- No cross-domain, multilingual, urgency or department evidence.
- Oracle review uses labels a real reviewer does not have. The controlled labelling protocol is [research/reviewflow/human_pilot/PROTOCOL.md](../research/reviewflow/human_pilot/PROTOCOL.md).

The earlier passenger-experience studies remain available from the
[research overview](RESEARCH.md). They are a separate evidence track, not the input to this
workflow.
