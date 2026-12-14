# Do Conv kernels use their width: result (job 10712). Rule: [RULE.md](RULE.md)

Live kernels only; Conv K=4, 50M, non-deduped. Ranges are over seeds 0-2.

| Conv K=4 | live kernels of 4,096 | effective slots (1-4), median | max share, median | collapsed (max share > 0.9) | parallel, median | energy share, slots 0-3 (about) |
|---|---|---|---|---|---|---|
| k=5, default revival | 954-974 | 2.91-2.98 | 0.49-0.50 | 1.8-2.5% | 0.59-0.61 | .53 .21 .14 .12 |
| k=5, revival at 1M | 1,678-1,937 | 1.91-1.92 | 0.69-0.70 | 3.4-3.8% | 0.50-0.51 | .67 .18 .09 .06 |
| k=20, default revival | 1,253-1,272 | 2.93-3.34 | 0.42-0.49 | 7.1-9.0% | 0.59-0.61 | .54 .19 .14 .13 |
| non-causal k=5, seed 0 | 1,257 | 3.50 | 0.37 | 2.7% | 0.56 | .23 .31 .27 .19 (self = 1) |
| random initialization | all | 4.0 | 0.26 | 0% | 0.70 | .25 each |

"Live" here means fired on the 128 held-out documents (23-47% of kernels). The training live fraction quoted elsewhere (0.34-0.55) is a different
measure.

## Reading

**Established.** Few kernels collapse onto one slot (2-9%). In the causal runs, slot 0 holds 0.53-0.67 of the energy on average; in the non-causal run the firing slot holds 0.31. Parallel is 0.50-0.61: below the
random start (0.70) and far above 0, so the other slots partly repeat the firing slot's direction. With faster revival, more kernels were live and
they were more concentrated on the firing slot (all three seeds).

**Not established.** Whether the remaining use of width is learned or left over from the initialization, which also spreads over all four slots.
`posthoc_freq.py` splits live kernels by how often they fire (designed after seeing this table). Non-causal is one seed and, at 3.5 effective slots,
is closest to the random start.

## Split by firing count (job 10713, `posthoc_freq.py`)

Top quartile of live kernels by firing count (80-91% of all firings), median effective slots, seeds 0-2:

| setting | effective slots | max share |
|---|---|---|
| k=20 default | 1.36-1.37 | 0.85 |
| k=5, revival 1M | 1.67-1.71 | 0.74-0.76 |
| k=5 default | 1.77-1.85 | 0.71-0.73 |
| non-causal k=5 (one seed) | 2.28 | 0.61 |

Rarely firing kernels sit near the random start (3.6-4.0 slots in the default-revival runs). Under the frozen reading: **at k=20, frequently firing
kernels concentrate on the firing slot (<=1.5); at k=5 it is unresolved (between 1.5 and 2.5).**

## Learned or left over from the random start (job 10714, `RULE_init.md`)

Rebuild check passed for the k=5 default, k=20 default and non-causal dictionaries. **It failed for the three k=5 revival-1M dictionaries**, which
are excluded (their rarest kernels had already moved: full cos about 0.06 against a control of 0.015).

| top firing quartile | off retained | full cos to own start | mean energy share of slots 0-3 |
|---|---|---|---|
| k=20 default | 0.001 | 0.03 | .84 .10 .04 .02 |
| k=5 default | 0.002-0.003 | 0.04-0.05 | .69-.72 .16 .07-.08 .05-.06 |

Verdict under the frozen rule (<= 0.1): **the off-slot content of frequently firing kernels is mostly learned**, not left over. Controls 0.0004-0.0005.
There is not much of it (about 16% of the energy at k=20, about 30% at k=5), and parallel 0.53-0.59 says it partly repeats the firing slot's
direction. Rarely firing kernels in the k=20 default runs are still close to their start (full cos 0.93-0.95).
