# Faster revival, both models: result. Rule: [RULE.md](RULE.md)

Post hoc sensitivity check. Non-deduped, hook 9, seed 0, stored FVE. The preregistered comparison (dead_after 10M) stays the headline.

| Tokens | Model | dead_after 10M | dead_after 1M | own gain | live 10M -> 1M |
|---|---|---|---|---|---|
| 50M | Conv K=4 | 0.7333 | 0.7797 | +0.046 | 0.35 -> 0.55 |
| 50M | BatchTopK k=20 | 0.8615 | 0.8641 | +0.003 | 0.67 -> 0.92 |
| 500M | Conv K=4 | 0.7986 | 0.8094 | +0.011 | 0.75 -> 0.97 |
| 500M | BatchTopK k=20 | 0.8852 | 0.8874 | +0.002 | 0.97 -> 0.99 |

| Tokens | gap at 10M | gap at 1M | part from the revival setting |
|---|---|---|---|
| 50M | 0.128 | 0.084 | 0.044 (a third) |
| 500M | 0.087 | 0.078 | 0.009 (a tenth) |

The new gap at 500M is above 0.02, so **the reconstruction verdict is unchanged**: Conv reconstructs worse than the matched baseline. At 500M with
revival, 97% of Conv's features are live and it still trails by 0.078, so unused features do not explain the gap. The three FVE predictions held; the BatchTopK
50M live fraction (0.92) landed just above its predicted 0.75-0.90. One seed at 500M; three at 50M for Conv. Stored cross-entropy (8 windows): Conv 0.872 -> 0.885, BatchTopK 0.953 -> 0.959; use `recheck2`.

**Held-out (pile-10k, `recheck2`), 500M:** gap 0.0975 at 10M (0.8738 against 0.7763), 0.0874 at 1M (0.8753 against 0.7879). Cross-entropy
recovered on 128 documents: BatchTopK 0.939 -> 0.942, Conv 0.814 -> 0.834; deficit 0.125 -> 0.108. Verdict unchanged.
