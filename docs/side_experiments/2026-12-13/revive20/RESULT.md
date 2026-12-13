# 20 codes per token with faster revival: result. Rule: [RULE.md](RULE.md), [ADDENDUM.md](ADDENDUM.md), [ADDENDUM2.md](ADDENDUM2.md)

50M, non-deduped, seeds 0-2, `recheck4` (88 runs; only the two known const diagnostics fail to reproduce).

| arm, k=20, revival 1M | stored FVE | held-out FVE | CE recovered | live | against BatchTopK, held-out FVE |
|---|---|---|---|---|---|
| BatchTopK | 0.864-0.868 | 0.851-0.854 | 0.915-0.919 | 0.91-0.93 | |
| Conv K=2 | 0.855-0.856 | 0.840-0.842 | 0.900-0.902 | 0.78-0.80 | -0.010 to -0.014 |
| Conv K=4 | 0.819-0.820 | 0.800-0.802 | 0.848-0.851 | 0.51-0.53 | -0.050 to -0.053 |
| Conv K=4 non-causal (reads later tokens) | 0.854 | 0.838 | invalid (leak) | 0.77-0.79 | -0.013 to -0.016 |

**Verdicts under the frozen rule.**
1. **Dead kernels:** Conv K=4 is **below** BatchTopK (3/3, both measures). Faster revival moved the held-out gap only from -0.052..-0.057 to
   -0.050..-0.053. Conv's live fraction is still far below BatchTopK's, so **dead kernels are not ruled out**.
2. **Width:** every seed of each wider kernel is below every seed of the narrower one on both measures: **FVE falls with width** (K=1, 2, 4). Width is confounded with
   kernel count here (16,384, 8,192, 4,096 at equal parameters); `../big4` is the run that separates the two.
3. **Causal:** non-causal is **above** causal (3/3). It sees the future, so this is not a like-for-like gain.

**With `tmass2` / `tfreq2` (ADDENDUM).** Top firing quartile (88-94% of firings), median effective slots: K=2 1.26-1.27 of 2; K=4 causal 1.37-1.38 of
4; non-causal 1.51-1.52. Frequently firing kernels still concentrate on one slot. Over all live kernels K=4 causal reads 3.6, driven by rarely
firing ones.
