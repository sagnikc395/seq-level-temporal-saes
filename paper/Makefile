.PHONY: all clean stage1

all:
	latexmk -pdf -halt-on-error -file-line-error -interaction=nonstopmode -jobname=related related-preview.tex

# Stage 1 section on its own (#37). Regenerate stage1_numbers.tex first: python analysis/workshop_numbers.py
stage1:
	tectonic stage1-preview.tex

clean:
	latexmk -C -jobname=related related-preview.tex
