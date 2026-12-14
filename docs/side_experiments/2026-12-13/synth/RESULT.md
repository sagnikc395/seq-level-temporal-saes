# Planted temporal structure: result (jobs 10779-10781, 2026-12-13). Rule: RULE.md (frozen before the run).

**Verdict: no advantage shown.** Conv, trained on reconstruction alone, does not integrate context even when it is planted.

Denoising, R2 of the hidden state, k chosen per seed on the selection split, test split reported (seeds 0, 1, 2):

| arm | chosen k | test R2 | codes per position |
|---|---|---|---|
| raw x_t ridge (one-token ceiling) | - | .440 .439 .441 | - |
| BatchTopK | 8 8 12 | .439 .439 .441 | 7.8 7.9 12.0 |
| causal Conv K=4 | 8 8 8 | .437 .437 .441 | 7.8 7.7 7.7 |
| non-causal Conv K=4 | 12 12 12 | .349 .341 .333 | 11.8 11.8 11.9 |
| window control: BatchTopK codes t-3..t | | .530 .530 .533 | |
| window control: BatchTopK codes t-1..t+2 | | .582 .582 .584 | |

Both Conv arms fail all three readings (uses context, beats one token, beats the window control). The gate passed.
Covering code: causal Conv .401-.407 vs control .400-.403; non-causal .503-.514 vs control .523-.526.

Coupling, gAUC (best k per seed):

| n_parents | BatchTopK | causal Conv | non-causal Conv | reading |
|---|---|---|---|---|
| 5 | .637 .641 .661 (k=1) | .641 .631 .629 (k=1) | .608 .669 .627 (k=1) | no advantage |
| 10 | .969 .990 .990 (k=1) | .929 (k=5) .990 .990 (k=1) | .867 .949 (k=1) .929 (k=8) | at ceiling, not read |

n_parents=10 trend gate passed (BatchTopK .983 at k=1, .759 at k=8). Predicted "Conv beats one token a little on denoising": wrong.

**What it does and does not mean.** The window control shows the information is there in sparse codes. With one code per position,
reconstructing x_t needs only the emission at t, so the loss gives no reason to encode the persistent state (an explanation, not tested).
It does not show that Conv cannot use context, and neither task plants a fixed multi-token motif.

**Reported only, post hoc, not a win.** gAUC at fixed k, per seed (0, 1, 2):
- 5 parents, k=5: causal Conv .563 .584 .592, BatchTopK .355 .373 .386; non-causal .388 .402 .369.
- 5 parents, k=8: causal .539 .563 .506, non-causal .516 .598 .598, BatchTopK .445 .447 .482.
- 10 parents, k=5: causal .929 .929 .622, BatchTopK .867 .602 .847. **Not consistent across seeds.**

So at 5 parents causal Conv keeps more of the hidden footprint at fixed k=5 and 8 (all seeds), and non-causal at k=8 (not at k=5, where seed 2 is
below BatchTopK), while at the best k BatchTopK equals or beats both.
Conv writes 4x the entries. Max-over-slots gAUC gives Conv 4x the candidate directions and is not comparable.

**Against the paper.** In our reimplementation BatchTopK reaches the one-token ceiling (.44); their TopK reported .36. Cause unknown; their 10M
dead threshold (never firing at this run length) is one candidate. Ours used 200k for all arms.
