# Side experiments, 2026-12-12 (exploratory)

None of this is a preregistered result, and none of it changes a verdict on H1 to H4. Each folder holds the rule that was fixed before its numbers were read, the code, and the outputs. These are committed together, so git does not show the order; the dated log `delim_screen/RUNLOG.md`, with file hashes, is the record of it.

## 1. How much of a BatchTopK SAE's error could earlier positions remove? (`headroom/`)
Ridge regression from hook 9 activations onto the residual of a frozen SAE, scored on held-out shards. **No verdict.** Two designs failed their own calibration check, in opposite directions. The check compares the k = 5 reading with what Conv K=4 actually gained over BatchTopK k = 5 (+0.0072 and +0.0144 FVE).

| design | reading at k = 5 | primary (deduped 500M, k = 20) |
|---|---|---|
| v1: every regression also sees the current position | 0.0028 (too low) | 0.0015 |
| v2: earlier positions only | 0.044 (too high) | 0.0084 [0.0083, 0.0086], between the 0.005 and 0.02 lines |

v2 was designed after v1's numbers had been read. What the runs do show:
- A linear map from the current position alone already removes 39% of the residual at k = 20 and about 73% at k = 5.
- Future positions predict the residual almost as well as past ones (81% as much at k = 20, 95% at k = 5).

The result files omit the per-shard sums, so the bootstrap intervals cannot be recomputed from them alone.

## 2. Delimiter-order screen (`delim_screen/`)
Does Pythia-160m-deduped carry the order of `( [ {` against `[ ( {` across several positions at hook 9? **Not eligible** at filler distance 0, 8 or 24: one position already decodes the order (AUROC 0.99 to 1.00), the model favours `)` whatever the order, and patching the four readout positions moves the decision by under 1%.

## 3. Why Conv K=4 trails BatchTopK
No fault was found in the Conv model or its training path: at K = 1 it matches BatchTopK (0.8618 against 0.8615, 50M, seed 0). The likely cause is the design together with the write budget.
- A code at position t reads t-3..t and writes t..t+3, so three of its four taps forecast positions it has not seen.
- Under the write budget, Conv K=4 makes 5 new codes per position; BatchTopK makes 20.
- At 50M, non-deduped, seed 0: Conv 0.7333; BatchTopK k = 5, 0.7261 (M = 16,384) and 0.7189 (M = 4,096); Conv on shuffled token order 0.7091; non-causal Conv 0.7587.
- Zeroing the forward taps of the trained model drops FVE to 0.6089, so the taps are used.
- Not ruled out: dead atoms. At 500M, 75 to 77% of Conv atoms are alive against 97% for BatchTopK. A lower learning rate was never tried.

## Sentence-structure probing (`probe/`)
Do Conv features predict whether a quote or bracket is still open better than BatchTopK features do? **No: Conv is worse at every setting and in every seed pair** (20 probe features: Conv 0.56, BatchTopK one position 0.65, four positions 0.68; chance 0.5). Frozen rule, reproduction gates and limitations in that folder.

## The deduped CE-loss gap (`ce_eos/`)
The deduped runs report clean cross-entropy 5.05 against 3.59 for the non-deduped model. **Cause found:** the deduped model gives the end-of-document token effectively zero probability (744.8 nats against 3.6, on 4 of 2,040 positions); everywhere else the two models score 3.598 and 3.594. **Do not quote the deduped CE-recovered values** until they are recomputed without those targets.
