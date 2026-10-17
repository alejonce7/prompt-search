.PHONY: install test lint experiments plots clean

install:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

test:
	python -m pytest -q

lint:
	ruff check src tests experiments

experiments:
	@echo "TODO: python -m experiments.run_all --config configs/default.yaml"

plots:
	@echo "TODO: python -m experiments.make_plots"

clean:
	rm -rf .pytest_cache **/__pycache__
