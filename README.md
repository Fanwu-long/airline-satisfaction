# ReviewFlow

[![Python](https://img.shields.io/badge/Python-3.10–3.14-356C8C)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/Code-MIT-00877e)](LICENSE)

**Let the model send the messages it is sure about. Keep the uncertain ones for people, even when the review queue is full.**

A message arrives and the model says "card not working" with confidence 0.52. Sending it
immediately is about as likely to be wrong as right, and nobody would know. ReviewFlow keeps
it in today's limited review queue. When that queue is full, the message waits instead of
being silently sent. If a person corrects it, the original suggestion remains.

On 3,080 customer-test messages not used for tuning, 2,681 can pass unopened, with a point
estimate of 112 wrong. Of the 399 held back, 194 are actual model errors.

[中文](README.zh-CN.md) · [Five-minute start](docs/QUICKSTART.md) · [Browser demo](docs/demo.html) · [Story and evidence](docs/REVIEWFLOW.md) · [Earlier research track](docs/RESEARCH.md)

> Local prototype. It binds to 127.0.0.1, has no login, and does not claim measured time
> savings, urgency detection or production readiness. Reviewer agreement on a selected queue
> is not unbiased model accuracy.

## What it does

| Step | What happens | What it refuses to do |
|---|---|---|
| **Import scores or text** | CSV/JSON probabilities, a hand-written demo, or text scored by one trusted local model | Upload a model file, guess a missing probability, or renormalise a bad row |
| **Freeze a policy** | Threshold, per-batch review capacity, optional random audit | Auto-route a weak or tied score because the queue is full |
| **Spend the budget** | Lowest confidence first; overflow stays `pending` | Recycle a slot after someone marks a case `unable` |
| **Record the person** | Approve, correct within the label set, or mark unable | Overwrite the original prediction or treat the correction as ground truth |
| **Export** | Decision CSV and append-only event JSON | Claim the SQLite file is tamper-proof |

![Five explicit stages: scores, frozen policy, queue states, human decision, local audit](reports/figures/reviewflow/workflow.png)

## What changes for 3,080 real test messages

![The same 3,080 messages: 2,681 can leave automatically with 112 errors, while reviewing the least certain 616 finds 257 of 306 model errors](reports/figures/reviewflow/outcome_comparison.png)

The left panel answers how many messages leave automatically: 2,681 need not be opened,
and the point estimate says 112 of them are wrong (4.18%). Its exact 95% Wilson interval is
3.483%–5.003%. The stored four-decimal bound rounds this to 5.00%, so the
result does not prove the pre-registered 5% limit. The right panel answers a different
question: reviewing the least certain 20% of all 3,080 messages reaches 84% of model errors.
It is not the queue created by the left panel, and the two numbers must not be multiplied.

The evidence is a frozen TF-IDF baseline on [BANKING77](https://aclanthology.org/2020.nlp4convai-1.5/)
(Casanueva et al., ACL 2020; CC-BY 4.0): 77 customer intents, 10,003 train / 3,080 official test.
The test split was not used to fit the model, the temperature or the threshold.
[Protocol](docs/reviewflow/BENCHMARK_PROTOCOL.md).

![A 5% accepted-error target, chosen on a held-out policy split, accepts 87% of test messages at 4.2% error](reports/figures/reviewflow/risk_coverage.png)

A threshold selected for at most 5% accepted error on a held-out policy split has a test
point estimate of **4.18%** (112 / 2,681) while sending **87.05%** automatically. The exact
Wilson 95% interval is **3.483%–5.003%**, so the pre-registered limit is met by the point
estimate but not strictly contained by the interval. Sending every message automatically is
wrong **9.94%** of the time.

The threshold holds back **399** messages. Reviewing all of them, assuming every correction
is right, leaves **3.64%** error across the batch. Reviewing only its least certain 200 or
100 leaves **5.97%** or **7.76%**. Those are the staffing choices for this policy. They are
separate from the 20% sample drawn from all 3,080 messages below.

![The 399 messages held back by the frozen threshold, with residual error after three review sizes](reports/figures/reviewflow/threshold_review.png)

![Reviewing the least confident 20% captures 84% of model errors, against 20% for a random queue](reports/figures/reviewflow/review_yield.png)

| Review budget | Model errors captured by the low-confidence queue | Same-size random queue | Queue error rate |
|---:|---:|---:|---:|
| 5% | 33.01% (6.60×) | 5% | 65.58% |
| 10% | 55.56% (5.56×) | 10% | 55.19% |
| 20% | 83.99% (4.20×) | 20% | 41.72% |
| 30% | 92.48% (3.08×) | 30% | 30.63% |

The diamonds on the figure are a hypothetical perfect reviewer, computed from ground truth.
They are an upper bound, not a measured saving. Temperature scaling leaves accuracy at 90.06%
and cuts test ECE from 0.1751 to 0.0072, so the threshold is attached to a probability that
was actually checked. [Full story](docs/REVIEWFLOW.md).

## Run it locally

```bash
python -m pip install -e ".[reviewflow]"
python scripts/fetch_banking77.py
python -m reviewflow benchmark
python -m reviewflow serve --model artifacts/reviewflow/benchmark/model
```

Open `http://127.0.0.1:8765`. Without a model artifact, score import and the fictional demo
still work. To try it without installation, open the [browser-only demo](docs/demo.html):
six hand-written messages, with approve, correct, and unable saved only in the browser.
Raw BANKING77 text stays in ignored `data/external/`; only hashes and aggregates
are committed.

![Local workbench on a hand-written six-message demo](reports/figures/reviewflow/workbench.png)

![One message scored by the trained local model: 77 intents, auto-routed, prediction retained](reports/figures/reviewflow/workbench-model.png)

Screenshots are from a real local session of this workbench, at desktop and phone width,
with no external fonts, CDN or cross-origin calls.

## Papers behind the workflow

| Idea | Source | How it shows up |
|---|---|---|
| Selective prediction | [Geifman & El-Yaniv, NIPS 2017](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) | Accept only above a development-set risk target. Not their finite-sample certificate. |
| Selective training | [SelectiveNet, ICML 2019](https://proceedings.mlr.press/v97/geifman19a.html) | Cited as a later method. Not implemented. |
| Learning to defer | [Mozannar & Sontag, ICML 2020](https://proceedings.mlr.press/v119/mozannar20b.html) | Needs expert decisions this dataset does not have. |
| Risk control | [Angelopoulos et al., ICLR 2024](https://iclr.cc/virtual/2024/poster/19529) | Motivates reporting expected risk. The number here is empirical, with a Wilson interval. |
| The task | [Casanueva et al., ACL 2020](https://aclanthology.org/2020.nlp4convai-1.5/) | 77 intents. Not urgency, department, fraud or payment approval. |

## Scope

This repository also keeps an earlier, separate research track on passenger-experience
surveys: missing answers, calibration and review cost. It is not an input to ReviewFlow.
[Research overview](docs/RESEARCH.md) · [中文](docs/RESEARCH.zh-CN.md) · [Documentation index](docs/INDEX.md).

Passenger-experience studies, the historical competition code, and this review desk answer
different questions. Do not read a survey NLL, a contest score or a queue agreement rate as
evidence for one another.
