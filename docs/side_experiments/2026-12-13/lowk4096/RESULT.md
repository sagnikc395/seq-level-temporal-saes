# BatchTopK with Conv's atom count at k=5: stored result (jobs 10785-10790). Held-out read pending (recheck6). Rule: RULE.md.

| arm (50M, dead 1M, k=5) | stored FVE, seeds 0 1 2 | live | writes |
|---|---|---|---|
| causal Conv K=4, M=4,096 | .780 .778 .779 | .55 .50 .50 | 19.7 |
| BatchTopK M=16,384 | .738 .738 .737 | .10 .11 .22 | 4.9 |
| BatchTopK M=4,096 (new) | .713 .716 .710 | .16 .17 .17 | 4.9 |

Stored reading: BatchTopK-4096 is below Conv by .064-.069 in all three seeds, so atom count does not explain the k=5 lead. Dead features are
NOT ruled out: BatchTopK-4096 has about 700 live atoms against about 2,000 for Conv. The 4x-writes confound remains. Under the registered
writes-matched budget Conv (.78) is still well below BatchTopK k=20 (.87).
