# Sparse probing on the structural behavior: result

Exploratory; decides no preregistered hypothesis. Rule: [RULE.md](RULE.md), frozen before any SAE probe was fitted. COOK job 10592.

**Conv is worse than BatchTopK at every k, in every seed pair.** The rule's label for all six comparisons is "no advantage shown"; the
differences are in fact negative with every 95% interval excluding zero.

Gates: the dataset hash matched; the raw-activation probes reproduced Stage 1 exactly (test AUROC 0.755 one position, 0.783 four positions,
same chosen C); every dictionary's FVE on these items is above 0.6 (BatchTopK 0.856, Conv 0.746 at 500M; 0.666 and 0.640 at 50M).

| Arm | k | Test AUROC, seeds 0, 1, 2 | Mean | Active codes at the probed position(s) |
|---|---|---|---|---|
| A1, BatchTopK one position (tau 1, 1, 3) | 1 | 0.556 0.554 0.544 | 0.551 | 21.7 |
| B4, BatchTopK four positions | 1 | 0.540 0.542 0.544 | 0.542 | 86.5 |
| C1, Conv one position | 1 | 0.520 0.521 0.521 | 0.521 | 5.4 |
| A1 (tau 3, 3, 3) | 5 | 0.631 0.631 0.608 | 0.623 | 21.5 |
| B4 | 5 | 0.639 0.636 0.628 | 0.634 | 86.5 |
| C1 | 5 | 0.556 0.558 0.551 | 0.555 | 5.4 |
| A1 (tau 3, 3, 3) | 20 | 0.651 0.647 0.637 | 0.645 | 21.5 |
| B4 | 20 | 0.682 0.678 0.682 | 0.681 | 86.5 |
| C1 | 20 | 0.556 0.563 0.554 | 0.558 | 5.4 |

| Comparison (mean over seeds, 95% interval) | k = 1 | k = 5 | k = 20 |
|---|---|---|---|
| C1 - A1 | -0.031 [-0.043, -0.018] | -0.068 [-0.093, -0.044] | -0.087 [-0.112, -0.063] |
| C1 - B4 | -0.021 [-0.031, -0.013] | -0.080 [-0.100, -0.059] | -0.123 [-0.148, -0.099] |

All six BH-adjusted p-values are 0.0002, the smallest 10,000 draws can give.

## Descriptive, none of these a claim
- **There is information across tokens here.** B4 beats A1 at k = 20 (0.681 against 0.645), as the raw probes do. One Conv position does not carry
  it. B4 chooses from four times as many features.
- **More training did not help.** Conv at 500M scores about the same as Conv at 50M (0.555 against 0.558 at k = 5).
- **Fewer active codes does not remove the loss.** With one feature each, Conv still loses (0.521 against 0.551).
- **Token-order control** (50M, one seed): normal minus shuffled-order Conv is +0.002 (k = 1), +0.019 [0.008, 0.032] (k = 5), +0.013
  [-0.000, 0.027] (k = 20). It is not credited, there being no win to credit; the shuffled model also reconstructs these items worse, so the
  difference may be reconstruction quality rather than order.
- Every SAE probe is far below the raw-activation probes, so this is a statement about sparse codes with k of 20 or fewer.

## Limitation of the design
C1 reads the Conv codes at one position (about 5 active). Under the project's effective-L0 basis, the representation that writes position t is the
Conv codes at t-3..t (about 21 active). That arm was not in the rule. It would also read seven tokens, so it is not a clean comparison, and
running it now, after a loss, would be post hoc.
