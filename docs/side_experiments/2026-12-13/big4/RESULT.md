# Conv K=4 with 16,384 kernels (4x parameters, 4x writes, a diagnostic): width costs at equal kernel count

Rule: RULE.md. Seeds 0 1 2 in every cell. Scores from `recheck.py`; all 9 dictionaries below reproduce their stored FVE.

| arm (50M, dead 1M, non-deduped) | stored FVE | held-out FVE | held-out CE recovered | live | writes |
|---|---|---|---|---|---|
| Conv K=4, M=16,384, k=20 | .837 .839 .839 | .821 .822 .823 | .873 .877 .875 | .33 .34 .34 | 78.2 |
| BatchTopK, M=16,384, k=20 | .864 .868 .865 | .851 .854 .852 | .915 .919 .917 | .92 .93 .91 | 19.8 |
| Conv K=4, M=4,096, k=20 | .819 .820 .820 | .800 .801 .802 | .848 .851 .850 | .51 .52 .53 | 78.9 |

- **Frozen verdict: width costs at equal kernel count.** All three seeds are below BatchTopK on stored FVE (-.026 to -.029) and held-out FVE
  (-.029 to -.032). Held-out CE recovered is also below.
- Four times as many kernels moves held-out FVE up by .020-.021, from about .801 to .822. The gap to BatchTopK goes from about .051 to .030,
  so fewer kernels explains part of the gap and not all of it.
- Live fraction is .34, against .92 for BatchTopK and .52 for the 4,096-kernel Conv. Dead kernels are not ruled out as part of the rest.
