# Paper: both versions from one source (tex/body.tex).
#   make            numbers, figures and both PDFs into build/
#   make pdf        only the two PDFs (from the committed numbers and figures)
PY ?= ../.venv/bin/python
OUT = build

.PHONY: all numbers figures pdf clean
all: numbers figures pdf

numbers:
	cd .. && $(PY) paper/analysis/numbers_tex.py

figures:
	cd .. && $(PY) paper/analysis/fig_anchor.py && $(PY) paper/analysis/fig_paper.py

pdf:
	mkdir -p $(OUT)
	cd tex && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../$(OUT) paper-named.tex
	cd tex && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../$(OUT) paper-anon.tex

clean:
	rm -rf $(OUT)
