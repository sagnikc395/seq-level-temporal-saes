# Pilot kernel-width ablation: result. Rule: [RULE.md](RULE.md)

50M, non-deduped, default settings, equal parameters, writes and firing rate. Not the registered Stage 3 grid.

| K | M | k | stored FVE, seeds 0-2 | live fraction | writes |
|---|---|---|---|---|---|
| 1 (BatchTopK) | 16,384 | 20 | 0.8615, 0.8656, 0.8635 | 0.67-0.70 | 19.7-19.9 |
| 2 | 8,192 | 10 | 0.7983, 0.8006, 0.7996 | 0.32-0.36 | 19.8-19.9 |
| 4 | 4,096 | 5 | 0.7333, 0.7356, 0.7373 | 0.34-0.35 | 19.7-20.0 |
| 8 | 2,048 | 2.5 | 0.6534, 0.6569, 0.6545 | 0.32-0.34 | 19.6-19.7 |

Every seed of each wider kernel is below every seed of the narrower one, so: **reconstruction falls as the kernel gets wider**. All within the
write budget.

Held-out (pile-10k, `recheck2`), seeds 0-2: FVE K=1 0.847-0.850, K=2 0.776-0.779, K=4 0.704-0.708, K=8 0.614-0.619; cross-entropy recovered on 128
documents K=1 0.912-0.916, K=2 0.819-0.823, K=4 0.705-0.711, K=8 0.531-0.575. Same order at every step.

**Read with this:** at matched writes, kernel width and codes per position change together (k = 20, 10, 5, 2.5). At the same codes per position
Conv is level with BatchTopK: K=2 0.798-0.801 against BatchTopK k=10 0.8045 (one seed); K=4 0.733-0.737 against BatchTopK k=5 (revival 4M)
0.733-0.738. So the fall follows fewer fresh codes per position, not kernel width as such. K=8 has no k=2.5 reference. The figure caption
must say this.

**Superseded, 2026-12-13:** "at the same codes per position Conv is level with BatchTopK" no longer holds once BatchTopK gets the same
revival setting: Conv is ahead at 5 codes and below at 10, 20 and 40 ([../lowk/RESULT.md](../lowk/RESULT.md), [../revive20/RESULT.md](../revive20/RESULT.md), [../wide8/RESULT.md](../wide8/RESULT.md)).
