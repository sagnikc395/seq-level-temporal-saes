# Context correction (#15): design

Written 2026-12-08, before any real SAE exists for it. Code: `src/stsae/measure/context_correction.py`.
Source for the published method: arXiv 2607.17117 v3.

## Question

Past SAE codes can remove some of the current token's reconstruction error. How much of that is a feature persisting
(the past code writes along its own direction), and how much is ordered change (feature i at t−τ writes along feature j at t)?

## Taken from the paper

- x̂_ctx = x̂_base + W_dec (w_τ ⊙ f(t−τ)), one weight per feature per lag, each lag fitted on its own.
- AdamW, lr 5e-3, weight decay 1e-3, 10 epochs.
- 200 fit documents, 100 evaluation documents. Lags 1, 2, 4, 8, 16, 32.
- Error removed = 1 − SSE_ctx / SSE_base.
- Control: past activations from shuffled documents, refitted with the same budget.
- Published values (Pythia-160M-deduped, "layer 8", BatchTopK): 0.89% at lag 1, 0.22% at lag 32; control slightly below zero.

## Our choices, because the paper does not state them

- Codes come from the inference path (global threshold).
- Every lag is scored on the same targets: SAE index s ≥ 46 (start of G plus the largest lag).
- SSE is pooled over evaluation documents; intervals resample documents (2,000 draws).
- Two fit seeds, SSE_ctx averaged per document. Batch of 256 targets. Weights start at zero.
- The control takes the same position in another document; no document keeps its own.
- One document per row. The training cache packs several documents into a window, so it is not used.
- The SAE must be read at the `hidden_states` index it was trained on. The paper does not say what its "layer 8" indexes,
  so a mismatch with the published number cannot be pinned on either side.

## Pairs (ours)

Lags 1, 2, 4, 8 only (lag lift stops at 8). Everything is selected on the fit documents.

- Ordered pairs: `lag_lift.ordered_pairs` at its proposed thresholds (symmetric screen q ≤ 0.10 and at least 10
  co-occurrences, then a one-sided sign test over documents with BH, at least 5 documents with a nonzero
  difference, then lift at least twice the reverse lift). The thresholds are proposals until recorded as an
  amendment in `PREREGISTRATION.md`, and must be recorded before any real 16k run.
- B = the number of ordered pairs at that lag. Zero is a result.
- Diagonal comparison: the B atoms whose own lag co-firing most exceeds the within-document shuffle.
- Random-pair control: B pairs i ≠ j drawn from eligible atoms.
- Incremental: all diagonal weights plus the ordered pairs, against all diagonal weights plus the same number of
  pairs that pass the symmetric screen but not the ordering test.

Variants with different weight counts are never compared; the code raises.

## Decided 2026-12-08, before any real SAE exists

**Replication line:** the diagonal at lag 1 removes **less than 1%** of the error, read on the non-deduped SAE, with the
deduped one reported beside it. A miss is reported with its number. 0.89% was measured on the deduped model, so a
faithful non-deduped run could land at 1% to 1.5% and still miss.

## PROPOSED, not decided

These need a yes before any real SAE is read. The code computes everything they need and applies neither.

1. **Extra conditions on the replication line:** the lower interval is above zero, it beats the shuffled control, and it
   falls with lag. The raw lag-1 value is compared with 0.89% only if the shuffled-past control is near zero, as in the
   paper; otherwise the number that counts is natural minus control.
2. **Which comparison is the main one?** Proposed: matched weight count (`pairs - diagonal_top`) as primary,
   incremental (`diagonal+pairs - diagonal+symmetric`) as secondary.

## Reading the output

A raw "error removed" can be positive with no memory at all: if the base residual has a non-zero mean, positive past
codes can absorb it from any document. On the dummy SAE with random inputs, natural and shuffled past both gave 4.7%.
Read the `- shuffled past` rows.

## Not done

- No real run. It needs the token-level BatchTopK baseline (grid row 0), which has not been trained.
- No extraction step for the 300 documents.
- The issue's known-answer gate (below 1% at lag 1) is therefore open. The tests here use planted data.
