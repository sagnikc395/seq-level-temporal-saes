# Read: CORE_IDEA.pdf (the team's idea note)

`papers/CORE_IDEA.pdf`, "Sequence-Level Temporal Sparse Coding: Discovering Dynamic Motifs in Autoregressive Language Models". Read in full 2026-11-11 (4 pages, the last nearly empty). This is the team's starting idea note, added to the repo by Sagnik on 2026-09-27, not a published paper. The project has moved on from it; `PLAN.md` and `PREREGISTRATION.md` are current.

## What it proposes
- **Conv-SAE:** replace single-vector dictionary atoms with causal temporal kernels of K tokens. A kernel is a sequence of K vectors, so a feature can encode a change over time. Encoder: left-padded (K-1) causal 1D convolution, then TopK. Decoder: sum of the kernels convolved with the sparse activation traces.
- **Four models to compare:** standard SAE, T-SAE, causal Conv-SAE, non-causal Conv-SAE (to test whether any gain comes from causality specifically). Vary K to see at which scale structure appears.
- **Dynamic motif clamping:** inject a motif's whole unrolled kernel over the next K tokens (`x_{T+τ} += α D_τ`), instead of one static vector, to test whether the motif is a causal mechanism. Success is steering precision against perplexity damage on untargeted tokens.
- **Related work named:** standard SAEs and their instabilities; T-SAEs (arXiv 2511.05541) as the closest approach; convolutional sparse coding from audio and video.

## How it relates to what we do now (our reading)
- The kernel clamping idea became Stage 2's arm 7 (learned kernel) and H4; the success-versus-perplexity measure became the success-coherence AUC (see `PREREGISTRATION.md`).
- The note does not mention the Stage 1 measurement of whether information is spread over positions at all (H1), or Persistent SAEs (arXiv 2607.17117), which came later in our reading. See [persistent_saes_luo2026.md](persistent_saes_luo2026.md) and [tsae_bhalla2025.md](tsae_bhalla2025.md).
- Its claim that T-SAE "retains token-level dictionary vectors" matches our reading of the paper.
- The note also compares a non-causal Conv-SAE, to test whether a gain comes from causality specifically. The current grid (`configs/grid.yaml`) has only causal Conv-SAE rows, so that control is not in it.
