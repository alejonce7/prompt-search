.PHONY: install test lint experiments plots clean

install:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

test:
	python -m pytest -q

lint:
	ruff check src tests experiments

experiments:
	python -m experiments.run_all

plots:
	python -m experiments.plots

clean:
	rm -rf .pytest_cache **/__pycache__
