# Delimiter-order screen: frozen rule (written 2026-12-12, before any score is computed)

Model: EleutherAI/pythia-160m-deduped, revision 582159a2dfe3e712a8d47ae83dec95ae3bde8e7e (cached locally), hook 9 = `hidden_states[9]` = input to block 9.
Defaults below were chosen by the assistant so work could start; the user may overrule them, but not after the dev scores are read.

## Task
- A pair = same prefix words (1 to 8, the first without a leading space) and the same four filler words, differing only in opener order:
  A: ` ( [ {` -> correct closing ` } ] )`;  B: ` [ ( {` -> correct closing ` } ) ]`. The innermost opener `{` is fixed, so the first closer is the same.
- Layout: `<prefix words> <o1> <o2> <o3> <f1> <f2> <f3> <f4>` then the closing. Spaced delimiters only (compact forms merge tokens).
- **Readout window = the four filler tokens f1..f4**, the four positions just before the first closer. Their tokens are identical in both members of a pair; only the context (opener order) differs. The label is the opener order.
- Pair index i = 0..999, seed 20261212. **Dev = pairs 0..399. Holdout = pairs 400..999: never scored, never read, in this screen.**

## Gates (all must pass for the task to be eligible)
- **G0 tokenization (all 1000 pairs):** both members have equal length; token ids equal except at o1 and o2 (swapped); o3, the filler and the prefix are identical; each delimiter, in context, is a single token.
- **G1 preference (dev):** per condition (A, B) the unsteered model gives the correct closing a higher teacher-forced log-probability than the wrong closing in at least 75% of dev prompts, and the mean margin is positive in both conditions.
- **G2 reader (dev):** L2 logistic regression (C = 0.1, standardized features), grouped 5-fold cross-validation by pair, on hook-9 activations at f1..f4.
  Best single position AUROC `a1` must satisfy 0.65 <= a1 < 0.97 (the project's floor and ceiling, PREREGISTRATION.md).
  Window reader AUROC `aw` (all four positions concatenated). Matched control: the best single position plus the other three positions copied, slot for slot, from a randomly chosen different pair (seeded), AUROC `ac`.
  Control-adjusted gap `G = aw - ac` (the single-position part cancels). Require `G >= 0.03` and the 95% bootstrap lower bound over pairs (1000 resamples of the stored out-of-fold scores, no refit) above 0.
- **G3 patching ceiling (dev):** for each prompt p with partner q, patch the hook-9 activations at f1..f4 of p with those of q (same positions, same tokens) and compute `L = logp(closing_p) - logp(closing_q)` on the original, `L_patch` after patching, and `Lq = logp(closing_q) - logp(closing_p)` on q. Flip fraction `f = (L - L_patch) / (L + Lq)`; 1 means p behaves like q. Require the mean of `f` over dev prompts >= 0.25.
  Harness check (must pass or nothing is read): patching hook-9 activations at **all positions from o1 to f4** gives `f` within 0.05 of 1.
  Harness check 2: patching p's own activations into p changes nothing (max |L_patch - L| < 1e-4).

If any gate fails, the task is not eligible as a test of multi-position information and the failed gate is reported as the result. Gates are not weakened to pass.
