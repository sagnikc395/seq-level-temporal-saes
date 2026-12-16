# Read: Persistent Sparse Autoencoders (Luo, Espinosa Zarlenga, Jamnik, 2026)

arXiv 2607.17117, "Persistent Sparse Autoencoders: Learning Feature-Specific Timescales in Language Model Representations". Summarised on 2026-11-11 by an automated tool from the arXiv HTML text, then spot-checked against the PDF text; see the index (`README.md`) for exactly which numbers were checked. **Read in full:** method, setup, results, limitations, Appendices B and D. **Not read:** Appendices E to H (autointerp details, subject geometry, probing, prompt-injection details). Table 1's Pythia FVE rows, the training budget and the Appendix D and D.1 numbers below were checked against the PDF; the rest were not.

## One-sentence claim
Give each SAE feature its own memory length: a feature keeps a running average of its past activations, so some features follow the current token and others carry context over many tokens.

## Method
- Encoder is the usual BatchTopK. Each feature j then keeps a state `h_j(t) = λ_j h_j(t-1) + (1 - λ_j) a_j(t)`, an exponential moving average of its own past activations.
- Reconstruction is `x_hat(t) = W_dec h(t) + b_dec`. The recurrence is **diagonal**: a feature's state only ever writes along that feature's own decoder direction.
- `λ_j = 0.999 * sigmoid(l_j)`, with `l_j` initialised at 0.5. Small λ is a fast feature; large λ is a slow one.
- The state resets to zero at the start of every sequence. At inference the batch TopK is replaced by one global threshold.
- Training is reconstruction only, plus the standard dead-feature auxiliary loss (weight 0.03125). No partition of features and no contrastive term.

## Setup (the one we should match)
- Pythia-160M-**deduped**, layer 8 residual stream, d = 768. Also Gemma-2-2B layer 12.
- 16,384 features, BatchTopK k = 20, Adam lr 3e-4, 1,000 warm-up steps.
- Pile Uncopyrighted, BOS position removed. 244,140 steps of about 2,048 tokens, about **5e8 tokens**. Persistent SAEs use 8 contiguous sequences of length 256 per step.
- Baselines: BatchTopK, Matryoshka BatchTopK, T-SAE (20%/80% feature split for Matryoshka and T-SAE). Seeds are not stated in the text we read.

## Main results (as extracted; verify)
- Reconstruction is reported as fraction of variance explained (FVE), not CE-loss recovered and not L0. On Pythia, full-dictionary FVE is about 0.94 (BatchTopK), 0.92 (Matryoshka), 0.93 (T-SAE), 0.93 (Persistent). The authors call Persistent "competitive".
- Slow features (top 1% by λ) are smoother and more persistent than fast features (bottom 50%) or any baseline feature group. T-SAE's preset groups are not clearly separated by persistence.
- Fast features match or beat the best baseline on autointerp; interpretability falls as λ rises.
- Subject probing on spliced MMLU: choosing features by decreasing λ recovers most of the supervised-oracle AUC; baselines retain much less (values only in a figure).
- Prompt injection (Gemma-2-2B): slow-state features keep signal at distances up to 350 tokens; fast-state and baselines fall toward chance.

## Appendix B (training details)
Same setup as above. The state L0 settles around 400 to 500 active coordinates (state, not per-token). The share of the state carried from the previous step is about 0.5 on Pythia and 0.65 to 0.70 on Gemma. The (1 - λ) factor makes a constant input converge to itself, and λ_max < 1 gives finite memory.

## Appendix D (this is the part issues #14 and #15 replicate)
- **Empirical persistence of ordinary SAE features.** Lags 1, 4, 16, 32, 64, 128, 256, 512; documents up to 1,024 traced tokens; a feature needs at least 256 activation events and at least 64 valid anchors at each lag. Median persistence on Pythia: BatchTopK 0.618 at lag 1, 0.160 at lag 64, 0.096 at lag 512; Matryoshka 0.504, 0.108, 0.059. A shuffled-corpus control decays to about zero at long lags. Power-law tail exponent: about 0.32 on natural text versus about 0.87 to 0.92 shuffled.
- **D.1 context correction.** For each lag τ in {1, 2, 4, 8, 16, 32}, fit a head that predicts reconstruction error from past codes (192 natural documents to fit, 96 held out; up to 768 tokens per document after dropping 16 prefix tokens; AdamW, 10 epochs, lr 5e-3, weight decay 1e-3). Control: refit using context from a shuffled corpus, targets fixed. **Result on Pythia at lag 1: 0.89% (BatchTopK) and 0.61% (Matryoshka) of baseline error removed**; at lag 32: 0.22% and 0.13%. Gemma at lag 1: about 0.40%. Shuffled controls stay slightly below zero. Lag-1 head weights are mostly positive (76% to 91% positive).

## What the authors say is missing
One fixed persistence coefficient per feature; diagonal dynamics, so no interactions between features and no context-dependent reset. The prompt-injection study scores a replay monitor, not the original agent.

## What this means for us (our reading, not the paper's claim)
- **Same setup as our pipeline B.** Their model and layer match our deduped Stage 1 pipeline (which uses probes, not a dictionary), and their dictionary size and k match the Stage 3 baseline. That is why quoting their baseline numbers is reasonable, with one caution: they train on about 5e8 tokens, our cache is 50M plus 150M tokens (#3), so the numbers are comparable in setup but not in budget.
- **H1 and H4 framing.** A persistent feature is one direction repeated with a decay. A single persistent feature cannot represent a direction that changes from one position to the next, which a Conv-SAE kernel can (features with different timescales could combine into a changing direction; we have not tested this, nor how a Conv-SAE behaves on it). Our own Stage 1 look at the structural behavior found one class direction repeated across offsets (exploratory, training data only), which is the kind of signal a persistent feature already captures. So "window beats single position" on such a behavior would not distinguish a Conv-SAE from a Persistent SAE.
- **#14 and #15.** D.1 is the spec: per-lag head, held-out evaluation, shuffled control, and a replication check that error removed at lag 1 is below 1%.
- **Metric mismatch.** They report FVE; our eval also reports CE-loss recovered. Do not compare CE-loss recovered against numbers from this paper.

## Open questions
- The two papers report slightly different BatchTopK FVE on Pythia (T-SAE paper 0.95; this paper 0.94 +/- 0.01), each from its own run. Expect our own baseline to land in that neighbourhood, not on either number.
- Appendices E to H are unread.
