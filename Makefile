PYTHON ?= python3
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export PYTHONDONTWRITEBYTECODE := 1
export TZ := UTC
export FORCE_SOURCE_DATE := 1
export SOURCE_DATE_EPOCH ?= 1797033600

.PHONY: verify inputs ccf1 ccf2 lean figure paper arxiv
verify: inputs ccf1 ccf2

inputs:
	sha256sum --check --quiet SHA256SUMS

ccf1:
	$(PYTHON) scripts/replay_ccf1.py records

ccf2:
	$(PYTHON) scripts/replay_ccf2.py --mode fast

lean: inputs
	cd lean && lake build
	$(PYTHON) scripts/check_lean_inputs.py

figure:
	$(PYTHON) scripts/plot_profiles.py

paper:
	mkdir -p build/tex
	cd paper && pdflatex -halt-on-error -interaction=nonstopmode -file-line-error -output-directory=../build/tex main.tex > ../build/tex/pass1.txt
	cd paper && pdflatex -halt-on-error -interaction=nonstopmode -file-line-error -output-directory=../build/tex main.tex > ../build/tex/pass2.txt
	cp build/tex/main.pdf paper/ccf-profiles.pdf

arxiv: paper
	$(PYTHON) scripts/arxiv_source.py
