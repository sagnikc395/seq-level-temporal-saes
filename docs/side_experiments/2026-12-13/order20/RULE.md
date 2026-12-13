# Token-order control for the 20-code Conv. Written before the run. Advisor-specified.

Conv K=4, M=4,096, k=20, causal, `dead_after_tokens` 1M, 50M, non-deduped, **seed 0**, trained on within-window shuffled tokens
(`data.shuffle_tokens=true`, as `convK4-shuffled`). Compared with `convK4-k20-dead1m-s0` (natural order). Use: a later probe win by the natural-order
Conv is credited to learned token order only if it also beats this one. One seed, descriptive.
