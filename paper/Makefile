.PHONY: all acl-short clean

all: TEX = manuscript
acl-short: TEX = acl_short
all acl-short:
ifneq ($(shell command -v latexmk),)
	latexmk -pdf -halt-on-error -file-line-error -interaction=nonstopmode $(TEX).tex
else
	tectonic $(TEX).tex
endif

clean:
ifneq ($(shell command -v latexmk),)
	latexmk -C manuscript.tex acl_short.tex
else
	rm -f manuscript.pdf acl_short.pdf
endif
