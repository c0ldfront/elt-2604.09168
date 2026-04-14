.PHONY: install lint typecheck test cov audit all

VENV := .venv
PY := $(VENV)/bin/python

install:
	uv venv --python 3.12 $(VENV)
	. $(VENV)/bin/activate && uv pip install -e '.[dev]' --index-strategy unsafe-best-match

lint:
	$(PY) -m ruff check src tests

format:
	$(PY) -m ruff format src tests examples

typecheck:
	$(PY) -m mypy src/elt

test:
	$(PY) -m pytest -q

cov:
	$(PY) -m pytest --cov=elt --cov-report=term --cov-report=xml --cov-fail-under=85

audit:
	$(PY) -m pip_audit --strict || true

all: lint typecheck cov
