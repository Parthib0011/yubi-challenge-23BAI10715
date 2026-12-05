.PHONY: venv install run run-local quick test lint type bench stress ablation report wordcount clean

PYTHON ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,$(if $(wildcard .venv/bin/python),.venv/bin/python,python3.12))
IMAGE_NAME ?= pms-yubi:1.0.0

venv:
	uv venv --python 3.12 --seed .venv

install:
	$(PYTHON) -m pip install --upgrade pip==24.3.1
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps -e .
	$(PYTHON) -m pip freeze > requirements.lock

run:
	docker build -t $(IMAGE_NAME) .
	docker run --rm -v "$(CURDIR)/results:/app/results" $(IMAGE_NAME)

run-local:
	$(PYTHON) -m pms run --profile sample

quick:
	$(PYTHON) -m pms quick

stress:
	$(PYTHON) -m pms stress

ablation:
	$(PYTHON) -m pms ablation

bench:
	$(PYTHON) -m pms bench

report:
	$(PYTHON) -m pms report

wordcount:
	$(PYTHON) -m pytest tests/test_submission_wordcount.py

lint:
	$(PYTHON) -m ruff check .

type:
	$(PYTHON) -m mypy --strict src

test:
	$(PYTHON) -m pytest -q --cov=src/pms --cov-fail-under=85

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage
