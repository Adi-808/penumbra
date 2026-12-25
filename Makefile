# By Aditeya Natarajan.
PY ?= .venv/bin/python

setup:            ## create the environment and install everything
	python3 -m venv .venv && $(PY) -m pip install -e ".[dev]"
test:             ## run all automated tests
	$(PY) -m pytest -q
reproduce:        ## regenerate every result, figure and number
	$(PY) scripts/reproduce.py
report:           ## compile the PDF (needs tectonic or latexmk)
	cd report && (tectonic penumbra_report.tex || latexmk -pdf penumbra_report.tex)

.PHONY: setup test reproduce report
