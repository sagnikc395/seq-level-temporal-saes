# Read: Temporal Sparse Autoencoders (Bhalla et al., 2025)

arXiv 2511.05541 v2 (revised 2026-02-25), "Temporal Sparse Autoencoders: Leveraging the Sequential Nature of Language for Interpretability". This is the PDF in `papers/2511.05541v2.pdf`. Summarised on 2026-11-11 by an automated tool from the arXiv HTML text and spot-checked against text extracted from the PDF (Tables 1 and 2, the 20/80 split and the loss weight match). **Read:** method, setup, Tables 1 and 2, steering description, limitations. **Not read:** the last part of the appendices. Everything else is unchecked against the PDF; verify before quoting.

## One-sentence claim
Add a contrastive loss that makes a chosen subset of "high-level" features stay active across neighboring tokens, which separates meaning from syntax without supervision and does not hurt reconstruction.

## Method
- 16k features, split 20% high-level and 80% low-level (the same split as a Matryoshka SAE).
- Reconstruction: high-level features alone must reconstruct the input, plus a second term for the rest. The text's formula for the second term is ambiguous (it writes the full feature vector while the prose says "residual"); check the released code.
- Temporal contrastive loss on the high-level outputs only: cosine similarity between a token's high-level code and the previous token's, in an InfoNCE form where other sequences' pairs in the batch are negatives (this stops the features collapsing to constants). Weight α = 1.0.
- Training data are adjacent pairs (x_t, x_{t-1}), shuffled into batches. This needs a second batch of previous-token activations, so the batch gets smaller at a fixed memory.

## Setup
Pythia-160m layer 8 and Gemma2-2b layer 12; 16k features, BatchTopK k = 20 plus the usual auxiliary loss; trained on the Pile; probing on MMLU, Wikipedia and FineFineWeb. Token budget, context length, learning rate and batch size are not in the text we read.

## Results (as extracted; verify)
- Table 1, Pythia-160m, full-dictionary FVE: T-SAE 0.94, Matryoshka 0.95, BatchTopK 0.95; autointerp 0.81, 0.83, 0.85. Gemma2-2b: 0.75, 0.75, 0.76. High-level features are smoother in T-SAE.
- Table 2 ablations (Pythia-160m, differences from the full T-SAE, MMLU sparse probing at k = 5): replacing the contrastive loss by a plain squared-difference penalty gives smoothness +0.07 (worse) and semantic probing −0.07; a random partner within 25 tokens costs context-probing little (+0.11) but syntax −0.10; splits of 50:50 and 10:90 change little.
- Steering: success versus coherence over 30 features; T-SAEs are said to Pareto-dominate baselines, and baseline SAEs often produce repeated tokens at aggressive strengths. Judge: Llama-3.3-70B with manual checks. Exact scores are in figures only.

## Limitations the authors state
Needs the second batch (smaller batches); only one high/low split explored; the standard contrastive loss may not suit sparse non-negative SAE codes (a linearized alternative is proposed, untested); autointerp scoring is noisy.

## What this means for us (our reading)
- **Baseline.** Our `tsae` arm is a reimplementation (`CLAUDE.md` notes the caveat). Before quoting any T-SAE number, reproduce the Pythia FVE ballpark (about 0.94) with the paper's details, and settle the ambiguity in the second reconstruction term from the released code.
- **How it differs from the Conv-SAE idea.** T-SAE keeps token-level dictionary vectors and imposes temporal consistency through the activations; the Conv-SAE makes the dictionary element itself a K-step trajectory (`CORE_IDEA.pdf`).
- **Stage 2 judge.** Their steering protocol (success versus coherence, an LLM judge) is the model for our H2 harness and the success-coherence AUC; our compute nodes have no internet (#48), so the judge choice needs a decision.
- **H1.** T-SAE's "adjacent tokens share high-level features" is a persistence claim. Our structural behavior behaving like persistence fits that, but this is exploratory.

## Open questions
- Training token budget and optimizer settings (not in the text we read).
- The last appendices are unread.
