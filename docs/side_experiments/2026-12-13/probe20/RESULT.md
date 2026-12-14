# Structural probe at 20 codes: result (job 10778, 2026-12-13). Rule: RULE.md. Gates passed (raw probe matches Stage 1; FVE > 0.6).

**Verdict: no advantage shown.** Conv does not beat one token at any k, against BatchTopK or T-SAE (12 comparisons, BH).

Test AUROC, mean of seeds 0-2:

| k | BatchTopK one token | BatchTopK four tokens | Conv K=4 | T-SAE one token | T-SAE four tokens |
|---|---|---|---|---|---|
| 1 | .547 | .543 | .542 | .554 | .542 |
| 5 | .607 | .616 | .617 | .616 | .629 |
| 20 | .631 | .663 | .630 | .633 | .670 |

- At k=20 Conv is below four tokens: -.033 [-.055, -.011] against BatchTopK, -.040 [-.062, -.018] against T-SAE (BH .024, .007).
- "Conv matches four tokens" at k=1 is at the floor (every arm about .54) and carries no information.
- **Token order:** natural minus shuffled-trained Conv -.002, -.010, -.009 at k = 1, 5, 20, all intervals include 0. Nothing credited to order.
- Prediction (Conv .60-.66 at k=20, below four tokens, not .03 above one token) held.
- Caveats: Conv writes 4x as many entries; T-SAE is BatchTopK plus a contrastive term without the nested reconstruction, at default revival;
  post hoc, one behavior.
