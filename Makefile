PYTHON ?= python

.PHONY: install data train stack export figures demo api test lint format smoke clean

install:
	$(PYTHON) -m pip install -e ".[dev,api]"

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

test:
	pytest -q

lint:
	ruff check src tests api scripts
	ruff format --check src tests api scripts

format:
	ruff format src tests api scripts

smoke:
	airline-satisfaction train --smoke --model all --artifacts artifacts_smoke
	airline-satisfaction stack --artifacts artifacts_smoke

clean:
	rm -rf artifacts_smoke .pytest_cache .ruff_cache
