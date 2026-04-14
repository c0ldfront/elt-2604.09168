.PHONY: install install-cpu install-cuda install-dev-only lint typecheck test cov smoke audit all

VENV := .venv
PY := $(VENV)/bin/python
CUDA_INDEX := https://download.pytorch.org/whl/cu124
CPU_INDEX := https://download.pytorch.org/whl/cpu

# Default: auto-detect NVIDIA driver; pick CUDA wheels if present, else CPU.
install:
	@if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then \
		$(MAKE) install-cuda; \
	else \
		$(MAKE) install-cpu; \
	fi

install-cuda:
	uv venv --python 3.12 $(VENV)
	. $(VENV)/bin/activate && uv pip install 'torch>=2.5' --index-url $(CUDA_INDEX)
	. $(VENV)/bin/activate && uv pip install -e '.[dev]'

install-cpu:
	uv venv --python 3.12 $(VENV)
	. $(VENV)/bin/activate && uv pip install 'torch>=2.5' --index-url $(CPU_INDEX)
	. $(VENV)/bin/activate && uv pip install -e '.[dev]'

install-dev-only:
	. $(VENV)/bin/activate && uv pip install -e '.[dev]'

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

smoke:
	$(PY) examples/smoke_train.py

audit:
	$(VENV)/bin/pip freeze --exclude-editable | grep -v '^torch' > /tmp/elt-reqs.txt
	$(PY) -m pip_audit -r /tmp/elt-reqs.txt --strict

all: lint typecheck cov
