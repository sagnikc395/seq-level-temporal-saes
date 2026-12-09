.PHONY: all clean

all:
ifneq ($(shell command -v latexmk),)
	latexmk -pdf -halt-on-error -file-line-error -interaction=nonstopmode manuscript.tex
else
	tectonic manuscript.tex
endif

clean:
ifneq ($(shell command -v latexmk),)
	latexmk -C manuscript.tex
else
	rm -f manuscript.pdf
endif
