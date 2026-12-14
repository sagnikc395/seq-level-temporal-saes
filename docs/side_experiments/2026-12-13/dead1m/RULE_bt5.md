# BatchTopK at 5 codes with faster revival: the matched control. Written before the runs.

**Why.** "Conv beats BatchTopK at 5 codes per token" (50M: +0.007, +0.004, +0.010) rests on a baseline with about 90% of its features unused.
The fair-budget rule needs the baseline given the same help Conv got. Conv's side is finished: dead1m seeds 0-2, FVE 0.7797, 0.7780, 0.7789.

**Threshold.** A feature's expected firing rate is k/M per token. Conv: 5/4,096. BatchTopK here: 5/16,384, four times lower. So the threshold that
matches Conv's 1M is **`dead_after_tokens` 4M** (the 1M in RULE.md matches k=20/16,384, not this model). Three runs, seeds 0-2, 50M, non-deduped,
otherwise identical to `diag-bt-M16384-k5`. A 1M arm would help the baseline four times more than Conv was helped; it is not run.

**What decides.** Per seed pair, Conv dead1m minus BatchTopK dead4M, on the stored FVE **and** on held-out FVE (`recheck.py` part B, pile-10k).
- "Conv is ahead at 5 codes" only if all three pairs are positive on both.
- "BatchTopK is ahead at 5 codes" only if all three pairs are negative on both.
- Otherwise: no difference shown.
Live fraction and writes are reported for both. Cross-entropy recovered is taken only from the 128-document pass (`recheck.py` part C), not from
the stored 8-window value.

**Predicted** (guess): 4M FVE 0.735-0.775, live 0.15-0.45. Exploratory, post hoc; the preregistered comparison is unchanged.
