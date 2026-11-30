# Data

The repository does **not** redistribute competition data. Download it with the
Kaggle CLI after accepting the competition rules:

```bash
airline-satisfaction data --download
```

Expected layout:

```text
data/
├── raw/
│   ├── train.csv              # 699,635 rows x 23 columns
│   ├── test.csv               # 299,844 rows x 22 columns
│   └── sample_submission.csv
└── original/
    ├── train.csv              # original Invistico Airlines data
    └── test.csv
```

Sources:

| Data | Kaggle slug | Why |
| --- | --- | --- |
| Playground S6E10 | `playground-series-s6e10` | Competition train/test |
| Airline Passenger Satisfaction | `teejmahal20/airline-passenger-satisfaction` | Original, independent labels used for leakage-safe target encoding and the OGP teacher |

Data is subject to the respective Kaggle dataset/competition terms. Do not commit
it to the repository.
