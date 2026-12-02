# Data for the independent study

The controlled study uses only the source questionnaire version released at
[teejmahal20/airline-passenger-satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction).
It requires no competition participation, leaderboard submission, competition test set,
public OOF library, teacher or pretrained competition model.

Place its supplied files in data/original/train.csv and data/original/test.csv.
Keep the supplied boundary for pilot reproduction. Controlled v2 reconstructs development
partitions from source train.csv and draws its new same-source holdout from the pilot-unused
pool; it does not score source test.csv again. See the [frozen protocol](../research/experience_reliability/CONTROLLED_V2.md).

The source version contains 103,904 training and 25,976 test records, 22 modelling features,
a label, id, and CSV index. Independent research drops id/index and predicts
neutral OR dissatisfied=1. Missing overall satisfaction is the task assumption, not an input
feature; known overall answers must be used directly.

## Provenance and rights

The publisher says this is a cleaned version of John D's data. Collection institution,
dates, airline identity and redistribution terms are not independently established.
The listing says Other (specified in description); the upstream record says Unknown.
Do not call it a verified Invistico dataset or assume CC0. Download availability is not
proof of reuse or redistribution rights. Raw data are not committed.

The old competition teacher historically used the source train/test labels. This research
never loads it, but new same-source splits cannot be described as historically untouched
external validation. Exact duplicate audits do not prove absence of near duplicates or
collection dependence.

## External candidate

Official SFO annual airport surveys have catalogue metadata, with PDDL1.0 declared there;
sampled API access did not succeed in this environment. Airport experience is not the same
construct as airline satisfaction. See [access audit](../research/experience_reliability/EXTERNAL_DATA_AUDIT.md).

## Legacy data

The ignored data/raw directory and the airline-satisfaction data command belong to the
old competition workflow. They are preserved, not required by the independent research CLI.
See [legacy notes](../docs/legacy/INDEX.md).
