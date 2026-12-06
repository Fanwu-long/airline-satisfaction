# ReviewFlow

[![CI](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml)
[![Verified numbers](https://img.shields.io/badge/numbers-recomputed%20in%20CI-00877e)](https://github.com/Fanwu-long/airline-satisfaction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10–3.14-356C8C)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/Code-MIT-00877e)](LICENSE)

**ReviewFlow routes model scores through a frozen threshold and a fixed review budget. When the budget is spent, uncertain messages wait instead of being sent automatically.**

A message arrives and the model says "card not working" with confidence 0.52. Sending it immediately is about as likely to be wrong as right, and nobody would know. ReviewFlow puts it in today's review queue. If a person corrects it, the original suggestion stays in the record.

On 3,080 customer-test messages not used for tuning, 2,681 pass without review, with a point estimate of 112 wrong; 194 of the 399 held back are actual model errors.

[中文](README.zh-CN.md) · [Five-minute start](docs/QUICKSTART.md) · [Browser demo](docs/demo.html) · [Method and results](docs/REVIEWFLOW.md) · [Protocol](docs/reviewflow/BENCHMARK_PROTOCOL.md) · [Earlier research](docs/RESEARCH.md)

> Runs on 127.0.0.1 with no login. This benchmark measures model scores and queue ordering. [Limits](docs/reviewflow/BENCHMARK_PROTOCOL.md#9-known-limits).

## What it does

| Step | What happens |
|---|---|
| **Import scores or text** | CSV/JSON probabilities, a hand-written demo, or text scored by one trusted local model |
| **Freeze a policy** | Threshold, per-batch review capacity, optional random audit |
| **Spend the budget** | Lowest confidence first; overflow stays `pending` |
| **Record the person** | Approve, correct within the label set, or mark unable |
| **Export** | Decision CSV and append-only event JSON |

Hard constraints in `src/reviewflow/engine.py`: no model upload, no guessed probability for a missing score, no renormalising a bad row, no auto-routing when the queue is full, no slot recycling after `unable`, no overwrite of the original prediction. The event log is append-only at the application layer; the owner of the SQLite file can edit it directly.

![Five explicit stages: scores, frozen policy, queue states, human decision, local audit](reports/figures/reviewflow/workflow.png)

## Results on 3,080 test messages

![The same 3,080 messages: 2,681 can leave automatically with 112 errors, while reviewing the least certain 616 finds 257 of 306 model errors](reports/figures/reviewflow/outcome_comparison.png)

Left: 2,681 messages (87.05%) leave without review; 112 are wrong (4.18%, Wilson 95% 3.483%–5.003%). The upper bound sits just above the 5% target, so the target is met by the point estimate only. Right: reviewing the least certain 20% of all 3,080 messages reaches 84% of model errors. The two panels use different denominators; their numbers are not combined.

Two baselines were measured under the same protocol: TF-IDF plus logistic regression (published below) and a fine-tuned DistilBERT (91.56% test accuracy, 92.24% coverage at 4.68% accepted error). The transformer result is in [research/reviewflow/benchmark_results_transformer.json](research/reviewflow/benchmark_results_transformer.json) and does not replace the TF-IDF figures.

The model is a frozen TF-IDF baseline on [BANKING77](https://aclanthology.org/2020.nlp4convai-1.5/) (Casanueva et al., ACL 2020; CC-BY 4.0): 77 customer intents, 10,003 train / 3,080 official test. The test split was not used to fit the vectorizer, the temperature or the threshold. [Protocol](docs/reviewflow/BENCHMARK_PROTOCOL.md).

![A 5% accepted-error target, chosen on a held-out policy split, accepts 87% of test messages at 4.2% error](reports/figures/reviewflow/risk_coverage.png)

A threshold selected for at most 5% accepted error on the held-out policy split (τ = 0.685) sends **87.05%** automatically on test at **4.18%** accepted error (112 / 2,681). The exact Wilson 95% interval is **3.483%–5.003%**; the stored four-decimal bound displays 5.00%. Always sending every message is wrong **9.94%** of the time.

The threshold holds back **399** messages. Under a perfect-review assumption, reviewing all of them leaves **3.64%** error across the batch; reviewing the least certain 200 or 100 leaves **5.97%** or **7.76%**. Those are staffing choices for this policy, distinct from the 20% sample drawn from all 3,080 messages below.

![The 399 messages held back by the frozen threshold, with residual error after three review sizes](reports/figures/reviewflow/threshold_review.png)

![Reviewing the least confident 20% captures 84% of model errors, against 20% for a random queue](reports/figures/reviewflow/review_yield.png)

| Review budget | Model errors captured by the low-confidence queue | Same-size random queue | Queue error rate |
|---:|---:|---:|---:|
| 5% | 33.01% (6.60×) | 5% | 65.58% |
| 10% | 55.56% (5.56×) | 10% | 55.19% |
| 20% | 83.99% (4.20×) | 20% | 41.72% |
| 30% | 92.48% (3.08×) | 30% | 30.63% |

The diamonds show a perfect-reviewer bound computed from ground truth; no human review was measured. Temperature scaling leaves accuracy at 90.06% and cuts test ECE from 0.1751 to 0.0072. [Method and results](docs/REVIEWFLOW.md).

## Run it locally

```bash
python -m pip install -e ".[reviewflow]"
python scripts/fetch_banking77.py
python -m reviewflow benchmark
python -m reviewflow serve --model artifacts/reviewflow/benchmark/model
```

Verify the published numbers from the pinned files:

```bash
python scripts/fetch_banking77.py
python scripts/verify_reviewflow.py
```

The second command retrains the CPU baseline and compares every published field except `fit_seconds`, `generated_at` and `runtime`. Protocol tag: [`protocol-reviewflow-v1`](https://github.com/Fanwu-long/airline-satisfaction/releases/tag/protocol-reviewflow-v1). Evidence release: [`evidence-reviewflow-v1`](https://github.com/Fanwu-long/airline-satisfaction/releases/tag/evidence-reviewflow-v1).

Open `http://127.0.0.1:8765`. Without a model artifact, score import and the hand-written demo still work. To try it without installation, open the [browser-only demo](docs/demo.html): six messages, with approve, correct and unable saved only in the browser. Raw BANKING77 text stays in the ignored `data/external/`; only hashes and aggregates are committed. A [seeded simulation](research/reviewflow/human_pilot/simulated/REPORT.md) exercises the review metrics; it is labelled simulation and is not human data.

![Local workbench on a hand-written six-message demo](reports/figures/reviewflow/workbench.png)

![One message scored by the trained local model: 77 intents, auto-routed, prediction retained](reports/figures/reviewflow/workbench-model.png)

Screenshots are from a real local session at desktop and phone width, with no external fonts, CDN or cross-origin calls.

## References

| Idea | Source | Used here |
|---|---|---|
| Selective prediction | [Geifman & El-Yaniv, NIPS 2017](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) | Development-set threshold against a stated risk target. |
| Selective training | [SelectiveNet, ICML 2019](https://proceedings.mlr.press/v97/geifman19a.html) | Cited as a later method. |
| Learning to defer | [Mozannar & Sontag, ICML 2020](https://proceedings.mlr.press/v119/mozannar20b.html) | Requires expert decisions this dataset does not have. |
| Risk control | [Angelopoulos et al., ICLR 2024](https://iclr.cc/virtual/2024/poster/19529) | Empirical accepted-error rate with a Wilson interval. |
| The task | [Casanueva et al., ACL 2020](https://aclanthology.org/2020.nlp4convai-1.5/) | 77 intents. |

The finite-sample certificate behind the first line, SelectiveNet's joint training, conformal risk control and urgency/department labels are outside this prototype; see [Limits](docs/reviewflow/BENCHMARK_PROTOCOL.md#9-known-limits).

## Extensions

A separately registered v2 protocol adds an interval-based threshold rule without touching the
v1 numbers above. Using the Wilson upper bound instead of the point estimate keeps the 5%
target at the interval level, and costs about four coverage points:

| Model | v1 coverage | v1 upper bound | v2 coverage | v2 upper bound |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 87.05% | 5.00% | 83.08% | 3.31% |
| DistilBERT | 92.24% | 5.52% | 88.41% | 4.21% |

Stability, method comparison and second-dataset checks are in
[research/reviewflow/exp_v2](research/reviewflow/exp_v2/). Split seeds move tau by about 0.05.
Three encoders were fine-tuned with three seeds each: mean coverage at the 5% bound is 90.99%
for DistilBERT, 92.23% for BERT and 94.74% for RoBERTa, and the bound is not seed-proof
(2/3 DistilBERT and 1/3 RoBERTa seeds exceed it, 0/3 for BERT). CLINC150 reproduces the queue
effect (84% of errors in the lowest-confidence 20%) but not the bound (6.67% upper), and
truncating text to half length is the worst perturbation. A SelectiveNet-style joint
rejection head keeps the bound at its own 90% coverage point but has a weaker review queue
(60–73% error capture at a 20% budget).

[Protocol](docs/reviewflow/EXP_V2_PROTOCOL.md) · [CRC report](research/reviewflow/exp_v2/CRC_REPORT.md) · [Stability](research/reviewflow/exp_v2/STABILITY_REPORT.md) · [Methods](research/reviewflow/exp_v2/COMPARISON_REPORT.md) · [External](research/reviewflow/exp_v2/EXTERNAL_REPORT.md)

## Earlier work

The passenger-experience reliability study (v2.0.0) and the original competition pipeline (v1.0.0) remain in [docs/INDEX.md](docs/INDEX.md). They answer different questions from this benchmark.

[Research overview](docs/RESEARCH.md) · [中文](docs/RESEARCH.zh-CN.md)
