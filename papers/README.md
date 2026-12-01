# Papers read for Issue #36

This is a narrative review of sources named by the proposal and Issue #36. It
is not a systematic search. `paper/related.tex` is an includable conference
section with author-year citations. The nonprinting LaTeX comments record exact
source locations for the issue's evidence gate; this index summarizes the
sources and their contributions.

## Fraser-Taliente et al. (2026), Natural Language Autoencoders

- **Source:** [Transformer Circuits](https://www.transformer-circuits.pub/2026/nla/index.html).
- **Read:** the NLA explanation and planned-rhyme steering analysis.
- **Contribution:** a direction applied at a newline changes rhyme completion
  in roughly half of samples; some completions are incoherent.
- **Boundary:** this is a specific NLA intervention on Claude, not a general
  single-position steering rate.

## Wu et al. (2025), AxBench

- **Source:** [arXiv:2501.17148v3](https://arxiv.org/abs/2501.17148v3); local copy:
  `papers/axbench.pdf`.
- **Read:** Gemma concept benchmark results and comparisons with prompting,
  ReFT-r1, DiffMean, and SAE steering.
- **Contribution:** prompting leads mean score; DiffMean outperforms SAE
  steering in the evaluated settings.
- **Boundary:** claims apply only to AxBench's models, concepts, and scoring
  setup.

## Bhalla et al. (2026), Temporal Sparse Autoencoders

- **Source:** [arXiv:2511.05541v2](https://arxiv.org/abs/2511.05541v2); local copy:
  `papers/2511.05541v2.pdf`.
- **Read:** the feature split, contrastive temporal objective, and token-level
  residual behavior.
- **Contribution:** high-level features receive a temporal-consistency
  objective; low-level features capture token-specific variation. The section
  describes the architectural limit narrowly: it does not explicitly
  parameterize directed lagged transitions between distinct feature identities.

## Luo et al. (2026), Persistent Sparse Autoencoders

- **Source:** [arXiv:2607.17117v2](https://arxiv.org/abs/2607.17117v2); local copy:
  `papers/2607.17117.pdf`.
- **Read:** feature-specific recurrence and the context-correction experiment.
- **Contribution:** diagonal recurrence models persistence; context correction
  tests past activity along the same feature direction and reports less than
  1% of baseline reconstruction error recovered at lag one.
- **Boundary:** appendices outside the material used for this draft were not
  checked.

## Finzi et al. (2026), From Entropy to Epiplexity

- **Source:** [arXiv:2601.03220v2](https://arxiv.org/abs/2601.03220v2); local copy:
  `papers/epiplexity.pdf`.
- **Read:** the bounded-observer definition and prequential estimator.
- **Contribution:** distinguishes learnable structural information under a
  compute bound from time-bounded unpredictable content; gives a loss-curve
  estimator for epiplexity.
- **Boundary:** the draft uses this as framing. Its linear-probe gap is not an
  epiplexity estimate.

## Verification notes

- `results/stage2/arms.csv` was checked. Its visible rows use `git_sha=example`;
  the draft reports no project steering outcome.
- ARS PDF preflight returned `UNAVAILABLE` because `pypdf` is absent. Relevant
  content was checked from PDFKit-extracted text; exact audit locations are in
  nonprinting comments in `paper/related.tex`.
