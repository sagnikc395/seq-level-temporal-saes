# Low code budgets with matched revival: result (recheck5, job 10783). Rule: RULE.md.

| arm (50M, dead 1M) | stored FVE, seeds 0 1 2 | held-out FVE | live | CE recovered |
|---|---|---|---|---|
| Conv K=4, k=5 | .780 .778 .779 | .757 .754 .757 | .55 .50 .50 | .780 .784 .785 |
| BatchTopK, k=5 | .738 .738 .737 | .709 .706 .709 | .10 .11 .22 | .716 .717 .721 |
| Conv K=4, k=10 | .787 .789 .789 | .764 .765 .769 | .62 .64 .65 | .794 .796 .803 |
| BatchTopK, k=10 | .814 .816 .815 | .793 .795 .795 | .34 .33 .42 | .841 .846 .844 |

**Verdicts (Conv minus BatchTopK, paired).** k=5: **ahead** (+.040 to +.042 stored, +.048 held-out, all three seeds). k=10: **below**
(-.026 to -.028 stored, -.026 to -.030 held-out). Live fractions of BatchTopK stay under 0.5, so the k=5 lead is **not stated as a kernel
effect** (rule). Conv writes 4x as many entries; post hoc, not the registered budget. CE recovered is the recheck value (128 pile-10k documents). The stored loss_recovered uses 8 training-corpus windows and is unreliable in both directions (stored minus recheck -.22 to +.12, median +.04); do not quote it.
