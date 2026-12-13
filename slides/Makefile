.PHONY: all clean

all:
ifneq ($(shell command -v latexmk),)
	latexmk -pdf -halt-on-error -file-line-error -interaction=nonstopmode main.tex
else
	tectonic main.tex
endif

clean:
ifneq ($(shell command -v latexmk),)
	latexmk -C main.tex
else
	rm -f main.pdf
endif
