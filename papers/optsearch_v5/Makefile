# Build the optsearch v5 paper. Toolchain: tectonic (user install, ~/.local/bin/tectonic, v0.15.0).
# Tectonic fetches TeX packages (incl. IEEEtran) on first use and caches them in ~/.cache/Tectonic.
TECTONIC ?= $(HOME)/.local/bin/tectonic
PYTHON   ?= python3
FIGSRC   ?= auto   # auto | final | dev

.PHONY: all pdf figs clean arxiv
all: figs pdf

figs:
	$(PYTHON) figures/make_figs.py --source $(FIGSRC)

pdf:
	$(TECTONIC) -X compile --keep-logs main.tex

# source tarball for arXiv (generated .bbl included; arXiv runs pdflatex)
arxiv: pdf
	$(TECTONIC) -X compile --keep-intermediates main.tex
	tar czf optsearch_v5_arxiv.tar.gz main.tex macros.tex refs.bib main.bbl figures/system.tex figures/*.pdf \
	  $$(test -f results_values.tex && echo results_values.tex)

clean:
	rm -f main.pdf main.log main.aux main.bbl main.blg main.out optsearch_v5_arxiv.tar.gz
