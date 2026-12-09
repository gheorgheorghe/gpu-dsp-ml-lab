SHELL := /bin/bash
VENV  := .venv
PY    := $(VENV)/bin/python
RUFF  := $(VENV)/bin/ruff
MYPY  := $(VENV)/bin/mypy

.PHONY: help lint typecheck verify-formal test check

help:
	@echo "Targets:"
	@echo "  make lint           Run Ruff static lint checks"
	@echo "  make typecheck      Run mypy type checks across Python scripts"
	@echo "  make verify-formal  Run Z3 SMT formal overflow proofs for ZU1CG INT8 networks"
	@echo "  make test           Run pytest suite (artifacts + C99 parity + Hypothesis properties)"
	@echo "  make check          Run full fast gate: lint + typecheck + verify-formal + test"

lint:
	$(RUFF) check .

typecheck:
	$(MYPY) *.py

verify-formal:
	$(PY) verify_int8_bounds_z3.py

test:
	$(PY) -m pytest -q test_gpu_lab.py test_quant_properties.py

check: lint typecheck verify-formal test
