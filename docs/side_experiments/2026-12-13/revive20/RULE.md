# 20 codes per token with faster revival: how much of the remaining gap is dead kernels, and how much is kernel width? Written before the runs.

**Post hoc, not the registered budget.** Designed after `codes20` finished (stored FVE 0.813-0.816 against BatchTopK 0.862-0.866, live 0.38
against 0.67-0.70). Matches codes per token; writes grow with K. Descriptive.

**Runs.** 50M, non-deduped, hook 9, `dead_after_tokens` = 1M, k = 20, equal decoder parameters.

| label | arm | M x K | writes per token | seeds |
|---|---|---|---|---|
| bt-k20-dead1m | BatchTopK | 16,384 x 1 | 20 | 1, 2 (seed 0 exists: 0.8641 stored, 0.8513 held-out) |
| convK2-k20-dead1m | causal Conv | 8,192 x 2 | about 40 | 0-2 |
| convK4-k20-dead1m | causal Conv | 4,096 x 4 | about 80 | 0-2 |
| convK4nc-k20-dead1m | non-causal Conv | 4,096 x 4 | about 80 | 0-2 |

**Read**, seed by seed, on stored FVE and on held-out FVE (one final `recheck.py` pass, script unchanged, after all training ends):
"above" = all three pairs positive on both; "level" = all three within +/-0.003 on both; "below" = all three under -0.003 on both; else "mixed".

1. **Dead kernels.** Conv K=4 minus BatchTopK, both at 1M. Also report how much of the default-revival gap (`codes20`) is gone, and both live
   fractions. If Conv's live fraction stays well below BatchTopK's, dead kernels are not ruled out as a cause of what remains.
2. **Width at fixed choices.** K=1 (BatchTopK), K=2, K=4. "FVE falls with width" only if every seed of each wider kernel is below every seed of
   the narrower one on both measures.
3. **Causal.** Non-causal K=4 minus causal K=4. **The non-causal encoder reads later tokens**, which BatchTopK and causal Conv never see, so a
   non-causal score above BatchTopK is not a like-for-like win.

**Revival.** The 1M dead threshold is equal in tokens, not in expected firings: at k=20 a Conv kernel expects about 4x as many firings per 1M
tokens as a BatchTopK feature. Read live-fraction differences with that in mind.

Cross-entropy recovered, live fraction and measured writes reported from the same pass.

**Already seen.** Non-causal Conv at k=5, default revival, seed 0 (`convK4-noncausal-s0`): 0.7587 stored, 0.7341 held-out, against causal
seed 0 at 0.7333 and 0.704. The non-causal prediction below leans on that, so it is not blind.

**Predicted** (guesses): causal K=4 0.83-0.85 (below BatchTopK); K=2 0.84-0.86; non-causal K=4 0.84-0.86, above causal; BatchTopK seeds 1-2 within
0.003 of 0.864.
