.DEFAULT_GOAL := help
.PHONY: help doctor setup check backup syntax dev test benchmark
PYTHON ?= .venv/bin/python

help:
	@echo 'Targets: help doctor setup check backup syntax dev test benchmark'
	@echo 'Run make setup once, then make check (syntax test).'
	@echo 'backup saves committed Git history only, outside this checkout.'

doctor:
	@for tool in git python3; do command -v "$$tool" || exit 1; done

setup: doctor
	python3 -m venv .venv
	.venv/bin/python -m pip install -r requirements.txt

check: syntax test
	git diff --cached --check

backup:
	@set -eu; umask 077; dir=$$(mktemp -d "$$HOME/$$(basename "$$PWD")-backup.XXXXXXXX"); \
	git bundle create "$$dir/history.bundle" HEAD --branches --tags; \
	git bundle verify "$$dir/history.bundle" >/dev/null; \
	echo "Committed history saved to $$dir/history.bundle"

syntax:
	"$(PYTHON)" -m compileall -q app

dev:
	"$(PYTHON)" -m uvicorn app.main:app --reload

test:
	"$(PYTHON)" -m unittest discover -s tests

benchmark:
	"$(PYTHON)" -m app.eval.benchmark
