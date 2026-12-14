# K=8 at 20 codes, and 40 codes for both arms: result (recheck5, job 10783). Rule: RULE.md.

| arm (50M, dead 1M) | stored FVE, seeds 0 1 2 | held-out FVE | live | CE recovered |
|---|---|---|---|---|
| BatchTopK k=20 (K=1) | .864 .868 .865 | .851 .854 .852 | .92 .93 .91 | .915 .919 .917 |
| Conv K=2 k=20 | .855 .856 .856 | .840 .840 .842 | .79 .80 .78 | .900 .901 .902 |
| Conv K=4 k=20 | .819 .820 .820 | .800 .801 .802 | .51 .52 .53 | .848 .851 .850 |
| Conv K=8 k=20 | .758 .749 .754 | .735 .728 .733 | .48 .53 .50 | .743 .696 .705 |
| BatchTopK k=40 | .898 .898 .898 | .887 .887 .887 | .96 .96 .95 | .949 .949 .950 |
| Conv K=4 k=40 | .855 .856 .858 | .840 .840 .842 | .54 .55 .57 | .901 .903 .906 |

**Verdicts.** Width at 20 codes: **FVE falls with width** (K=1 > 2 > 4 > 8, every seed, both measures). At 40 codes Conv K=4 is **below**
BatchTopK (-.040 to -.043 stored, -.045 to -.048 held-out). Post hoc, codes matched, writes about 4x (K=4) and 8x (K=8).

**CE note.** Stored loss_recovered for K=8 was .814 .477 .481; it is unreliable. CE recovered is the recheck value (128 pile-10k documents). The stored loss_recovered uses 8 training-corpus windows and is unreliable in both directions (stored minus recheck -.22 to +.12, median +.04); do not quote it.
