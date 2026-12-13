# Pilot ablation: kernel width at a matched budget, default settings, 50M. Written before the new runs.

This is **not** the registered Stage 3 grid (PREREGISTRATION.md lists K=2 and K=8 there as secondary rows).

**Seen already.** Seed 0 at 50M: K=1 0.862, K=2 0.798, K=4 0.733; K=4 seeds 1, 2 0.736, 0.737; BatchTopK (K=1) seeds 1, 2 0.866, 0.864.
This is an ablation for a figure, not an attempt to improve Conv, and no setting is tuned.

**Runs.** 50M, non-deduped, hook 9, default settings (`dead_after_tokens` 10M, lr 3e-4), M = 16,384/K, k = 20/K, so parameters, writes per token
(20) and expected firing rate per feature (20/16,384) are the same at every K. New: K=2 (M=8,192, k=10) seeds 1, 2; K=8 (M=2,048, k=2.5) seeds 0-2.
K=1 is the existing BatchTopK seeds 0-2; K=2 seed 0 and K=4 seeds 0-2 exist.

**Read.** Stored FVE, live fraction and measured writes at each K, every seed, whatever they show. Cross-entropy recovered only from the
128-document pass (`recheck.py` part C), not from the stored 8-window value. Held-out FVE (part B) is reported beside the stored one. "Reconstruction falls as the kernel
gets wider" is said only if at each step every seed of the wider kernel is below every seed of the narrower one. A K whose measured writes leave
20 +/- 10% is marked as off budget. Smoothness is not reported (attribution spread inflates it with K). No steering or probing claim follows.

**Predicted** (guess): K=8 FVE 0.64-0.69, below K=4.
