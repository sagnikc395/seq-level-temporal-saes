# BatchTopK with Conv's atom count at k=5: the lead survives

Rule: RULE.md. Seeds 0 1 2 in every cell. Scores from `recheck.py`; all dictionaries below reproduce their stored FVE.

| arm (50M, dead 1M, non-deduped) | stored FVE | held-out FVE | held-out CE recovered | live | writes |
|---|---|---|---|---|---|
| causal Conv K=4, M=4,096, k=5 | .780 .778 .779 | .757 .754 .757 | .780 .784 .785 | .55 .50 .50 | 19.8 |
| BatchTopK, M=4,096, k=5 | .713 .716 .710 | .679 .682 .680 | .671 .679 .673 | .16 .17 .17 | 4.9 |
| BatchTopK, M=16,384, k=5 | .738 .738 .737 | .709 .706 .709 | .716 .717 .721 | .10 .11 .22 | 4.9 |

- **Frozen verdict: lead survives.** BatchTopK with 4,096 atoms is below Conv in all three seeds, on stored FVE (-.062 to -.069) and held-out
  FVE (-.072 to -.078). Atom count does not explain the k=5 lead.
- **Not a matched-budget win.** Conv writes about 4 times as many entries per token (19.8 against 4.9).
- Dead features are not ruled out: BatchTopK-4096 has about 700 live atoms, Conv about 2,000.
- At a matched number of writes, Conv k=5 (held-out about .756) is well below BatchTopK k=20 (about .852).
