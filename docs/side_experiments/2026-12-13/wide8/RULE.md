# K=8 at 20 codes, and 40 codes for both arms. Written before these runs, after partial `revive20` results were seen.

**Post hoc, not the registered budget.** Seen before writing: `revive20` stored FVE for Conv K=2 (0.855, two seeds), causal K=4 (0.819-0.820,
three), non-causal K=4 (0.854, three), BatchTopK seed 0 (0.8641). Live fractions: Conv K=2 0.79, causal K=4 0.51-0.53, non-causal 0.77-0.79,
BatchTopK 0.92. CE recovered: K=2 0.927-0.929, causal K=4 0.889-0.893, BatchTopK 0.939, non-causal 0.976-0.979 (invalid: it sees later tokens,
`../revive20/ADDENDUM2.md`). From `tmass`: at k=20 frequently firing kernels put about 84% of their energy on the firing slot. No held-out values
from `revive20` yet.

All runs: 50M, non-deduped, hook 9, `dead_after_tokens` = 1M, seeds 0-2, equal decoder parameters.

| label | arm | M x K | codes k | writes per token |
|---|---|---|---|---|
| convK8-k20-dead1m | causal Conv | 2,048 x 8 | 20 | about 160 |
| bt-k40-dead1m | BatchTopK | 16,384 x 1 | 40 | 40 |
| convK4-k40-dead1m | causal Conv | 4,096 x 4 | 40 | about 160 |

**Read**, on stored and held-out FVE (`revive20` gets its own `recheck4` pass as soon as it ends; these get `recheck5` after they end):
1. **Width.** K=8 extends the curve K=1, 2, 4 at 20 codes. "FVE falls with width" only if every seed of each wider kernel is below every seed of the
   narrower one on both measures.
2. **Second sparsity point.** Conv K=4 minus BatchTopK at k=40, paired by seed: "above" / "level" (+/-0.003) / "below" / "mixed" as in
   `revive20`. Both arms get the extra codes; Conv is never given more codes than BatchTopK.

**Predicted** (guesses): K=8 0.75-0.79; BatchTopK k=40 0.89-0.91; Conv K=4 k=40 0.84-0.87, below.
