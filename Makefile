PYTHON ?= python

.PHONY: help reviewflow-install reviewflow-fetch reviewflow-benchmark reviewflow-serve research-install quality-demo study study-smoke study-report sfo-data sfo-study sfo-report synthetic-data test lint format install data train stack export figures demo api smoke clean

help:
	@echo "ReviewFlow: make reviewflow-install, reviewflow-fetch, reviewflow-benchmark, reviewflow-serve"
	@echo "Earlier research: make research-install, quality-demo, study, study-report"
	@echo "Official data: make sfo-data, sfo-study, sfo-report; fictional data: make synthetic-data"
	@echo "Legacy competition: make install first; then train, stack, export or api"

reviewflow-install:
	$(PYTHON) -m pip install -e ".[reviewflow,dev]"

reviewflow-fetch:
	$(PYTHON) scripts/fetch_banking77.py

reviewflow-benchmark:
	$(PYTHON) -m reviewflow benchmark

reviewflow-serve:
	$(PYTHON) -m reviewflow serve --model artifacts/reviewflow/benchmark/model

research-install:
	$(PYTHON) -m pip install -e ".[research,dev]"

quality-demo:
	$(PYTHON) -m airline_satisfaction.research.cli inspect-quality --input examples/reliability_inputs.csv --output reports/predictions/quality_demo.csv

study:
	$(PYTHON) -m airline_satisfaction.research.cli study

study-smoke:
	$(PYTHON) -m airline_satisfaction.research.cli study --smoke --out artifacts/controlled_smoke_local

study-report:
	$(PYTHON) -m airline_satisfaction.research.cli report

sfo-data:
	$(PYTHON) -m airline_satisfaction.research.cli fetch-sfo

sfo-study:
	$(PYTHON) -m airline_satisfaction.research.cli sfo-study

sfo-report:
	$(PYTHON) -m airline_satisfaction.research.cli sfo-report

synthetic-data:
	$(PYTHON) -m airline_satisfaction.research.cli synthetic-suite

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests api scripts
	$(PYTHON) -m ruff format --check src tests api scripts

format:
	$(PYTHON) -m ruff format src tests api scripts

# Retained competition-era commands: see docs/legacy/INDEX.md.
install:
	$(PYTHON) -m pip install -e ".[legacy,api,dev]"

data:
	airline-satisfaction data --download

train:
	airline-satisfaction train --model all

stack:
	airline-satisfaction stack

export:
	airline-satisfaction export

figures:
	airline-satisfaction figures

demo:
	airline-satisfaction predict --input examples/sample_passengers.csv --output reports/predictions/examples.csv --model-dir artifacts/model

api:
	uvicorn api.main:app --reload --port 8000

smoke:
	airline-satisfaction train --smoke --model all --artifacts artifacts_smoke
	airline-satisfaction stack --artifacts artifacts_smoke

clean:
	rm -rf artifacts_smoke .pytest_cache .ruff_cache
