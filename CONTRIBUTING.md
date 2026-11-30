# Contributing

Thanks for your interest! This is primarily a portfolio/research repository, but
issues and pull requests are welcome.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[dev,api]"
```

## Before opening a PR

```bash
ruff check src tests api
ruff format --check src tests api
pytest -q
```

Please:

* keep changes focused and add a test for new behaviour;
* never commit competition data, Kaggle tokens, or generated artifacts other than
  the deployment bundle;
* document any modelling change with a fold-wise comparison (OOF AUC, fold wins,
  correlation with the incumbent), not a single-fold gain.

## Reporting bugs

Open an issue with the command you ran, the full traceback, and your Python/OS
versions. If the bug is data-related, include the output of
`airline-satisfaction data` (no raw rows).
