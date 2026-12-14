# Does faster feature revival close part of the Conv-BatchTopK gap? Predictions and reading rule, written before the runs

## What was seen, and what that means
`dead_after_tokens` 10M -> 1M (a feature that has not fired for that long becomes a target of the revival loss) was tried on Conv only, after
seeing that about 35% of its features were in use at 50M. At 50M, seed 0: FVE 0.7797 against 0.7333 (three-seed range 0.7333-0.7373), live
fraction 0.55 against 0.35, writes 19.72. It and a lower learning rate (which did not help: 0.7199) were the only setting changes tried besides
a larger dictionary. No BatchTopK run has had the change, so the gain is not yet a fact about Conv against the baseline. The earlier
`runs50/PREDICTIONS.md` said no 500M run could finish before the report; that was wrong, and these runs follow its bar (FVE at least 0.745).

## Runs (non-deduped, hook 9, seed 0, the same code, data and evaluation as before)
| Run | Tokens | Compared with (same settings but dead_after 10M) | Stored FVE of that | Prediction |
|---|---|---|---|---|
| BatchTopK k=20, 16,384 atoms, dead1m | 50M | bt16k-batchtopk-s0-b50M | 0.864 | 0.862 to 0.874, live 0.75 to 0.90 |
| Conv K=4, 4,096 atoms, k=5, dead1m | 500M | bt16k-conv4-s0-b500M-nd | 0.799 | 0.805 to 0.830 |
| BatchTopK k=20, 16,384 atoms, dead1m | 500M | bt16k-batchtopk-s0-b500M | 0.885 | 0.884 to 0.890 |

## How they are read
At each budget: old gap = BatchTopK - Conv (dead_after 10M, seed 0); new gap = BatchTopK - Conv (both 1M). Report both gaps, each model's own
gain, and (old gap - new gap) as the part of the gap that came from Conv being held back by the revival setting.
- **50M control first.** Conv's own gain at 50M was +0.046. If BatchTopK k=20 gains about the same, the setting helps both models and the gap
  stands. If it gains clearly less, the difference is stated as a number, and the 500M pair decides.
- **The reconstruction verdict is unchanged** if the new gap at 500M is above 0.02 (the three-seed spread of any family is at most 0.004).
- If the new gap at 500M is 0.02 or less, the sentence "Conv reconstructs worse than the matched baseline" is withdrawn for this setting and
  three seeds are needed before anything else is said.
- This is a post hoc sensitivity check. The preregistered comparison (dead_after 10M) stays the headline and is not replaced.

## Why 1M is the same setting for both
A feature's expected firing rate is k/M per token: 20/16,384 for BatchTopK and 5/4,096 for Conv, which are equal. So 1M tokens without firing is
the same bar for both, and the setting is not tuned to Conv's sparsity.

## Scope
Non-deduped only. The deduped gap (0.077 at 500M) is not retested.
