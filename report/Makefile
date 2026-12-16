.PHONY: all clean stage1

all:
ifneq ($(shell command -v latexmk),)
	latexmk -pdf -halt-on-error -file-line-error -interaction=nonstopmode manuscript.tex
else
	tectonic manuscript.tex
endif

# Stage 1 section on its own (#37). Regenerate stage1_numbers.tex first: python analysis/workshop_numbers.py
stage1:
	tectonic stage1-preview.tex

clean:
ifneq ($(shell command -v latexmk),)
	latexmk -C manuscript.tex
else
	rm -f manuscript.pdf
endif
