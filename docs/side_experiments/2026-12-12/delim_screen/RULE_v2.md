# Delimiter-order screen: frozen rule v2 (written 2026-12-12 before any score is computed)

Changelog: v1 (RULE.md, sha256 f26ef20a...) was revised after advisor review and before any score existed (see RUNLOG.md). Changes: (1) the decision is a single next token after a fixed ` }`, not a 3-token closing; (2) the patching harness patches o1..`}` so it can reach 1 exactly; (3) the flip fraction is a ratio of sums; (4) likely outcomes are written down below; (5) a filler-distance grid d in {0, 8, 24} is added.
Model: EleutherAI/pythia-160m-deduped, revision 582159a2dfe3e712a8d47ae83dec95ae3bde8e7e (cached locally, offline), hook 9 = `hidden_states[9]` = input to block 9. The defaults below were chosen by the assistant so work could start; the user may overrule them, but not after dev scores are read.

## Task
- A pair = same prefix words (1 to 8, first word without a leading space) and the same filler words, differing only in opener order:
  A: ` ( [ {`, B: ` [ ( {`. The innermost opener `{` is fixed. Layout: `<prefix> <o1> <o2> <o3> <d extra filler words> <f1> <f2> <f3> <f4> }`.
- **Decision**: the next token after the ` }`. Correct next token: A -> ` ]`, B -> ` )`. The unsteered model's score is `L = log p(correct) - log p(wrong)` for that single position.
- **Readout window** = f1..f4, the four filler tokens just before the ` }`, identical tokens in both members; the ` }` itself is not in the window. The label is the opener order.
- Filler distance d (extra filler words between the openers and the window) in {0, 8, 24}. Pair index i = 0..999 per d, seed 20261212. **Dev = pairs 0..399. Holdout = pairs 400..999: never scored or read in this screen.**

## Gates, evaluated separately for each d
- **G0 tokenization (all 1000 pairs):** both members equal length; ids equal except at o1 and o2 (swapped); re-encoding the text (including the final ` }`) reproduces the ids; every delimiter is a single token.
- **G1 preference (dev):** per condition, `L > 0` for at least 75% of dev prompts, and the mean `L` is positive in both conditions.
- **G2 reader (dev):** L2 logistic regression (C = 0.1, standardized), grouped 5-fold CV by pair, hook-9 activations at f1..f4. Best single position AUROC `a1` with 0.65 <= a1 < 0.97 (PREREGISTRATION floor and ceiling). Window reader AUROC `aw` (four positions concatenated). Matched control: the best single position plus the other three slots copied from a different pair in the same fold (seeded); AUROC `ac`. `G = aw - ac` must be >= 0.03 with 95% bootstrap lower bound over pairs (1000 resamples of the stored out-of-fold scores) above 0. The best single position is chosen on the same out-of-fold scores (acceptable for a dev screen).
- **G3 patching ceiling (dev):** for prompt p with partner q: `L` (p), `Lq` = q's own `L`, `L_patch` = p's score (in p's orientation, correct minus wrong) after patching hook-9 activations at f1..f4 with q's. Primary **flip fraction `F = sum(L - L_patch) / sum(L + Lq)`** over dev rows (ratio of sums). Require `F >= 0.25`. Descriptive: the median per-prompt fraction over rows with `L > 0` and `Lq > 0`.
  Harness checks (must pass or nothing is read): patching **o1 through the ` }` position** with q's activations gives `F` within 0.01 of 1; patching p's own activations changes no score by more than 1e-4. Keep both (the second passes even if the hook did nothing; the first does not).
- **Selected d** = the smallest d for which G0-G3 all pass; if none passes, the screen reports which gate failed at each d and the task is not eligible. Gates are not weakened to pass.

## Likely outcomes (written before scoring, so a fail is not followed by a redesign)
- The openers sit only a few tokens back, so order is easy to read at almost any filler position. **A G2 failure on the 0.97 ceiling at d = 0 is likely**; larger d is the regime where the screen can pass.
- The ` }` position can re-read the openers directly in blocks 9-11 by attention, so **a small G3 window flip is likely**. A small flip is an informative result: steering the window positions at hook 9 cannot move this decision because the decision reads the openers directly. It would end Track A for this task at this layer, not call for a new design.
