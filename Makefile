# Thin wrapper over the Python CLI, for Linux, macOS and CI.
# On Windows without make, run the same commands directly, for example:
#   .venv\Scripts\python -m tabeval data
PYTHON ?= python

.PHONY: data dictionary splits explore all test

data:
	$(PYTHON) -m tabeval data

dictionary: data
	$(PYTHON) -m tabeval dictionary

splits: data
	$(PYTHON) -m tabeval splits

explore: data
	$(PYTHON) -m tabeval explore

all: dictionary splits explore

test:
	$(PYTHON) -m pytest
