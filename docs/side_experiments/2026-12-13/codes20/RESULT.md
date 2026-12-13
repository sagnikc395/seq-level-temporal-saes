# Conv K=4 with 20 kernels per token: result. Rule: [RULE.md](RULE.md)

**Verdict: below.** All three seed pairs are under -0.003 on stored and on held-out FVE. Not the registered budget (codes matched, writes x4).

| seeds 0-2, 50M, non-deduped | Conv K=4 k=5 | **Conv K=4 k=20** | BatchTopK k=20 |
|---|---|---|---|
| stored FVE | 0.733-0.737 | **0.813-0.816** | 0.862-0.866 |
| held-out FVE (`recheck3`) | 0.707-0.711 | **0.795-0.798** | 0.848-0.852 |
| cross-entropy recovered, 128 docs | 0.705-0.711 | **0.843-0.846** | 0.912-0.916 |
| live fraction (stored) | 0.34-0.35 | **0.38-0.39** | 0.67-0.70 |
| writes per token (stored) | about 20 | **about 79** | about 20 |

Held-out differences, Conv k=20 minus BatchTopK, by seed: -0.052, -0.057, -0.052. Against k=5, held-out FVE rose by about 0.088, so most of the
held-out gap (about 0.14 to 0.053) came with the small k. What remains is **unexplained**: Conv's live fraction is much lower, so dead kernels and
kernel width are both open (`../revive20/RULE.md`). Predicted FVE 0.80-0.85 (stored 0.813-0.816: inside).

`recheck3`: 77 runs, the only two that do not reproduce are the known const diagnostics.

**Update, 2026-12-13:** the gap left "unexplained" here was followed up in [../revive20/RESULT.md](../revive20/RESULT.md) (revival),
[../wide8/RESULT.md](../wide8/RESULT.md) (width and 40 codes) and [../lowk/RESULT.md](../lowk/RESULT.md) (5 and 10 codes).
