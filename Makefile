PYTHON ?= python

.PHONY: install data train stack export figures test lint format smoke clean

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

test:
	pytest -q

lint:
	ruff check src tests api
	ruff format --check src tests api

format:
	ruff format src tests api

smoke:
	airline-satisfaction train --smoke --model all --artifacts artifacts_smoke
	airline-satisfaction stack --artifacts artifacts_smoke

clean:
	rm -rf artifacts_smoke .pytest_cache .ruff_cache
