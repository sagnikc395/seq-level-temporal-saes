# Paper reads

One short note per paper we rely on: the claim, the method, the setup, the numbers we may quote, and what it means for H1 to H4. Plain English. Written so a teammate can check a number without reopening the PDF, and so we know what has and has not been read.

| Paper | Note | Read | Not read |
|---|---|---|---|
| Temporal SAEs (Bhalla et al., arXiv 2511.05541 v2; PDF: `../2511.05541v2.pdf`) | [tsae_bhalla2025.md](tsae_bhalla2025.md) | method, setup, Tables 1 and 2, steering, limitations | last appendices |
| Persistent SAEs (Luo et al., arXiv 2607.17117; PDF: `../2607.17117.pdf`) | [persistent_saes_luo2026.md](persistent_saes_luo2026.md) | method, setup, results, Appendices B and D | Appendices E to H |
| Our idea note (`../CORE_IDEA.pdf`) | [core_idea.md](core_idea.md) | all | none |

## PDFs
PDFs live in `papers/`, named by arXiv id. `2607.17117.pdf` was downloaded from `arxiv.org/pdf/2607.17117` on 2026-11-11 (1.4 MB; CC BY 4.0 per the arXiv abstract page; no version suffix, so it is whatever arXiv served that day: note the version when you check numbers).

## How these were made, and how far to trust the numbers
The notes were first written from the arXiv HTML text of each paper, passed through an automated summarizer. On 2026-11-11 the PDF text was then extracted (with `pypdf`) and these numbers were checked against it:

- **Persistent SAEs:** training budget (244,140 steps x 2,048 tokens = 499,998,720, about 5.0e8 tokens), model and layer, 16,384 features, k = 20, learning rate, warm-up, lambda_max 0.999, auxiliary loss weight, the Table 1 FVE rows for Pythia, the Appendix D persistence numbers (0.618 / 0.160 / 0.096), and the Appendix D.1 setup and results (192 / 96 documents, 0.89% and 0.61% at lag 1).
- **T-SAE:** Table 1 (Pythia and Gemma rows), Table 2, the 20% / 80% split and the weight of 1.0 on the temporal loss. The PDF text does not state a training token budget.

**Not checked against the PDF:** the steering and probing descriptions, the limitations paragraphs, Appendix B's state L0 figures, Persistent SAEs Table 3 and Appendices E to H, and everything in the "what this means for us" sections (those are our reading). Any other number that goes into the paper or into a baseline target must be checked against the PDF first.

## Not here yet
Papers the project relies on that nobody has written a note for: the BatchTopK paper, the epiplexity paper behind the Stage 3 go/no-go (`PLAN.md`, #16), and any others in the proposal's reference list. Add a note here only when someone has read the paper, and say what was read.

## Format for a new note
Citation line; what was read and not read; one-sentence claim; method; setup; results (flag unverified); limitations the authors state; what it means for us (labelled as our reading); open questions.
