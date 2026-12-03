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

## Official annual survey track — acquired

The official SFO2016/2017 CSVs, metadata and matching PDF codebooks have been downloaded
from DataSF and verified:3,087 and2,831 records, respectively. Data-set metadata declares
PDDL1.0, not CC0; attachments retain their applicable terms. Sources and hashes are in
[the manifest](../research/sfo_transfer/source_manifest.json). Raw files remain in ignored
data/external/sfo. A proxy was needed for the recorded download; the downloader accepts
an explicit optional proxy and never starts one itself.

Airport experience is a different construct from airline satisfaction. A separate
[2016-to-2017 task](../research/sfo_transfer/README.md) uses low Q7ALL overall ratings and
14 common component questions. It is not an external score for the prior airline model.
[The audit history](../research/experience_reliability/EXTERNAL_DATA_AUDIT.md) preserves both
failed direct requests and the later successful official download.

## Mechanistic synthetic track — explicitly fictional

A separate [synthetic suite](../research/synthetic_mechanisms/README.md) contains9,500 unique
fictional observations in18,500 rows including paired mask versions. It uses no source
survey or learned generator. Reference/shifted mechanisms and MCAR/MAR/MNAR missingness are
explicit and reproducible. Oracle probabilities and provenance columns are never inputs.
This track is for mechanism tests, not real passenger evidence or external validation.

## Legacy data

The ignored data/raw directory and the airline-satisfaction data command belong to the
old competition workflow. They are preserved, not required by the independent research CLI.
See [legacy notes](../docs/legacy/INDEX.md).
