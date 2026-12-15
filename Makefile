# Assumes an activated virtualenv. Override the interpreter with: make test PYTHON=path/to/python
PYTHON ?= python

.PHONY: install test lint run serve eval

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

run:
	@echo "run: demo script is added in a later phase"

serve:
	$(PYTHON) -m uvicorn web.app:app --port 8000

eval:
	@echo "serve:
	$(PYTHON) -m uvicorn web.app:app --port 8000

eval: harness is added in a later phase"
