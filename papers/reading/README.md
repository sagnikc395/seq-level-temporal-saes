# Paper reads

One short note per paper we rely on: the claim, the method, the setup, the numbers we may quote, and what it means for H1 to H4. Plain English. Written so a teammate can check a number without reopening the PDF, and so we know what has and has not been read.

| Paper | Note | Read | Not read |
|---|---|---|---|
| Temporal SAEs (Bhalla et al., arXiv 2511.05541 v2; PDF: `../2511.05541v2.pdf`) | [tsae_bhalla2025.md](tsae_bhalla2025.md) | method, setup, Tables 1 and 2, steering, limitations | last appendices |
| Persistent SAEs (Luo et al., arXiv 2607.17117; PDF: `../2607.17117.pdf`) | [persistent_saes_luo2026.md](persistent_saes_luo2026.md) | method, setup, results, Appendices B and D | Appendices E to H |
| Our idea note (`../CORE_IDEA.pdf`) | [core_idea.md](core_idea.md) | all | none |

## PDFs
PDFs live in `papers/`, named by arXiv id. `2607.17117.pdf` was downloaded from `arxiv.org/pdf/2607.17117` on 2026-11-11 (1.4 MB, no version suffix, so it is whatever arXiv served that day; note the version when you check numbers).

## How these were made, and how far to trust the numbers
The notes were written from the arXiv HTML text of each paper, passed through an automated summarizer, not from the PDF pages. **Nothing was checked against the PDF pages**, so treat every number as unverified. Some tables were also garbled in extraction. Rule: any number that goes into the paper or into a baseline target must be checked against the PDF first, and the note updated.

## Not here yet
Papers the project relies on that nobody has written a note for: the BatchTopK paper, the epiplexity paper behind the Stage 3 go/no-go (`PLAN.md`, #16), and any others in the proposal's reference list. Add a note here only when someone has read the paper, and say what was read.

## Format for a new note
Citation line; what was read and not read; one-sentence claim; method; setup; results (flag unverified); limitations the authors state; what it means for us (labelled as our reading); open questions.
