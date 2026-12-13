# Token-order control, Conv K=4 k=20, seed 0: result (recheck5). Rule: RULE.md. One seed, descriptive.

| trained on | stored FVE | held-out FVE | live | CE recovered |
|---|---|---|---|---|
| natural order | .819 | .800 | .51 | .848 |
| shuffled tokens | .755 | .733 | .55 | .755 |

Both are scored on normal-order text. Natural order is better by .067 held-out FVE, so the reconstruction does use token order seen in
training. On the structural probe the two are the same (probe20/RESULT.md). CE recovered is the recheck value (128 pile-10k documents). The stored loss_recovered uses 8 training-corpus windows and is unreliable in both directions (stored minus recheck -.22 to +.12, median +.04); do not quote it.
