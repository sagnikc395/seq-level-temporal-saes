# Does Conv lead at low code budgets once BatchTopK gets the same revival? Written before these runs.

**Post hoc, not the registered budget** (codes matched; Conv K=4 writes 4x as many entries as BatchTopK at the same codes, so under the
writes-matched budget this is not an equal comparison). Designed after seeing Conv K=4 k=5 at 1M revival (stored FVE 0.778-0.780) ahead of
BatchTopK k=5 at **4M** revival (0.733-0.738), where only 9-17% of BatchTopK's features were live. Advisor-reviewed.

All: 50M, non-deduped, hook 9, `dead_after_tokens` 1M, seeds 0-2, equal decoder parameters.

| label | arm | M x K | codes k | status |
|---|---|---|---|---|
| bt-k5-dead1m | BatchTopK | 16,384 x 1 | 5 | new, decisive |
| bt-k10-dead1m | BatchTopK | 16,384 x 1 | 10 | new |
| convK4-k10-dead1m | causal Conv | 4,096 x 4 | 10 | new |
| convK4-dead1m | causal Conv | 4,096 x 4 | 5 | exists |

**Read**, Conv minus BatchTopK at the same k, paired by seed, on stored and held-out FVE (`recheck.py`, script unchanged, one pass after these and
`wide8` end): "ahead" = all three pairs above +0.003 on both; "level" = all within +/-0.003; "below" = all under -0.003; otherwise mixed. Report both
live fractions. If BatchTopK's live fraction stays under 0.5 at 1M, any lead is stated with that caveat and not as a kernel effect.

With `revive20` (k=20) and `wide8` (k=40) this gives FVE against codes per token for both.

**Predicted** (guesses): BatchTopK k=5 0.75-0.79, so k=5 is level or mixed or Conv slightly ahead (under +0.02); k=10 BatchTopK 0.81-0.83, Conv
0.79-0.81, below.
