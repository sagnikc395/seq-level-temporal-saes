.PHONY: all clean

all:
	latexmk -pdf -halt-on-error -file-line-error -interaction=nonstopmode -jobname=related related-preview.tex

clean:
	latexmk -C -jobname=related related-preview.tex
