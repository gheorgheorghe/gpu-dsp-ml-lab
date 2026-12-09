SHELL := /bin/bash
VENV  := .venv
PY    := $(VENV)/bin/python
RUFF  := $(VENV)/bin/ruff
MYPY  := $(VENV)/bin/mypy

.PHONY: help lint typecheck test check

help:
	@echo "Targets:"
	@echo "  make lint       Run Ruff static lint checks"
	@echo "  make typecheck  Run mypy type checks across Python scripts"
	@echo "  make test       Run pytest verification suite (test_gpu_lab.py)"
	@echo "  make check      Run full fast gate: lint + typecheck + test"

lint:
	$(RUFF) check .

typecheck:
	$(MYPY) *.py

test:
	$(PY) -m pytest -q test_gpu_lab.py

check: lint typecheck test
