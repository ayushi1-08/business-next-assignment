# Assumes an activated virtualenv. Override the interpreter with: make test PYTHON=path/to/python
PYTHON ?= python

.PHONY: install test lint run serve eval eval-gate

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

# Example: make run Q="What is the forex markup?" CUSTOMER=CUST-2007
run:
	$(PYTHON) run.py "$(Q)" --customer $(CUSTOMER)

serve:
	$(PYTHON) -m uvicorn web.app:app --port 8000

# Real LLM when ANTHROPIC_API_KEY is set, else the offline FakeLLM.
eval:
	$(PYTHON) -m evals.run_evals

# What CI runs: offline, deterministic, fails on any safety failure or a pass-rate drop.
eval-gate:
	$(PYTHON) -m evals.run_evals --fake --gate
