# Assumes an activated virtualenv. Override the interpreter with: make test PYTHON=path/to/python
PYTHON ?= python

.PHONY: install test lint run eval

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

run:
	@echo "run: demo script is added in a later phase"

eval:
	@echo "eval: harness is added in a later phase"
