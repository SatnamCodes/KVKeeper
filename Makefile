# Short names for the commands we type every day.
# Run `make` to see this list. Each recipe line must start with a TAB, not spaces.
# Windows users: `make` is not installed by default. Run the plain commands from
# the README instead. This file is for Linux, macOS and CI.
.PHONY: help install test lint fmt clean

help:                                  # prints the targets and what they do
	@grep -E '^[a-z]+:.*#' Makefile | sed 's/:.*#/ -/'

install:                               # install the package and dev tools
	pip install -e ".[dev]"

test:                                  # run all tests, stop at the first failure
	pytest tests -q -x

lint:                                  # check style and obvious bugs
	ruff check .

fmt:                                   # fix style automatically
	ruff check --fix .
	ruff format .

clean:                                 # delete caches and build leftovers
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
