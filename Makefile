SHELL := /bin/bash
VENV  := .venv
PY    := $(VENV)/bin/python
RUFF  := $(VENV)/bin/ruff
MYPY  := $(VENV)/bin/mypy

.PHONY: help lint typecheck verify-formal test test-cpu check check-ci

help:
	@echo "Targets:"
	@echo "  make lint           Run Ruff static lint checks"
	@echo "  make typecheck      Run mypy type checks across Python scripts and gpu_lab/"
	@echo "  make verify-formal  Run Z3 SMT formal overflow proofs for ZU1CG INT8 networks"
	@echo "  make test-cpu       Run CPU-only Hypothesis quantization property tests"
	@echo "  make test           Run full pytest suite (GPU/artifacts + C99 parity + Hypothesis)"
	@echo "  make check-ci       Run CPU-hermetic CI gate (lint + typecheck + verify-formal + test-cpu)"
	@echo "  make check          Run full local gate (lint + typecheck + verify-formal + test)"

lint:
	$(RUFF) check .

typecheck:
	$(MYPY) *.py gpu_lab

verify-formal:
	$(PY) verify_int8_bounds_z3.py

test-cpu:
	$(PY) -m pytest -q --cov=gpu_lab --cov=prose_polisher.tech_voice_gate --cov-report=term-missing test_quant_properties.py test_perf_cpu.py test_cpu_artifacts_c99.py

test:
	$(PY) -m pytest -q --cov=gpu_lab --cov=prose_polisher.tech_voice_gate --cov-report=term-missing test_gpu_lab.py test_quant_properties.py test_perf_cpu.py test_cpu_artifacts_c99.py

check-ci: lint typecheck verify-formal test-cpu

check: lint typecheck verify-formal test
