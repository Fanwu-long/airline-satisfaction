# Design decisions and literature

ReviewFlow is a local routing/review prototype, not a renamed satisfaction predictor.
Generic engine accepts a full categorical probability vocabulary (two or more classes);
input adapters and learned models are replaceable. The first adapter is customer intent.

## Why this workflow exists

A classifier supplies a label. An operational decision also needs to know who owns an
uncertain case, whether review capacity exists, what remains pending, which decision
was human versus model, and how a later correction can be traced. A confidence dashboard
without those states does not complete the workflow.

The explicit states are auto_routed, review_queued, pending, reviewed and unable.
Queue capacity is a budget, not a reason to trust a dubious prediction. Human feedback
is recorded, not automatically treated as true or used to retrain a model. Corrections
are selected observations and cannot establish unbiased overall accuracy without an
independent outcome sample/random audit.

## Paper roles

- [Geifman & El-Yaniv, NIPS 2017](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)
  motivates selective prediction. Our first baseline is a development-selected confidence
  threshold; it is not the paper's complete SGR finite-sample certificate.
- [SelectiveNet, ICML 2019](https://proceedings.mlr.press/v97/geifman19a.html) jointly learns
  prediction and selection. It is a later training-method comparison, not an implementation
  claim or something a score-only adapter can reproduce automatically.
- [Mozannar & Sontag, ICML2020](https://proceedings.mlr.press/v119/mozannar20b.html) studies
  learning to defer with expert decisions. We do not have those decisions in BANKING77;
  the prototype is not an empirically validated L2D learner.
- [Casanueva et al., NLP4ConvAI 2020](https://aclanthology.org/2020.nlp4convai-1.5/) provides
  the BANKING77 intent task: 77 labelled intents, not urgency, department truth or review time.
  [Author dataset](https://github.com/PolyAI-LDN/task-specific-datasets#banking), CC-BY4.0.
- [SetFit, 2022](https://arxiv.org/abs/2209.11055) is a suitable future low-label text adapter.
  It is not bundled or claimed as tested in the first TF-IDF baseline. Code and checkpoint
  license/resource suitability require their own review.

## What can be measured now

Offline intent accuracy/macroF1/NLL/top3, empirical risk–coverage, same-budget comparisons,
queue/pending behaviour, optimistic-lock correctness, persistence and audit completeness.
A true label used to simulate a perfect reviewer is an oracle upper bound, not a human
performance measurement. Do not claim hours saved, urgency detection, ROI or improved
customer satisfaction without independent operational measurements.

## Security and local scope

Bind only 127.0.0.1; same-origin writes, strict validated data, no script injection through
text rendering, CSV formula escaping and no uploaded model files. These reduce prototype
hazards; they do not supply authentication, encryption-at-rest, tamper-proof logs, tenant
isolation, retention compliance or enterprise deployment readiness. The local SQLite state
contains input text and reviewer notes and must remain ignored/private.
