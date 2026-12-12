# Headroom measurement, design v2: frozen rule (written 2026-12-12 before any v2 number exists)

**Why v2 exists.** v1 (`HEADROOM_RULE.md`, results in `RESULT.md`) gave every variant the current position x_s. Because r_s = x_s - x_hat_s, a linear map from x_s already removes 39% (k=20) to 73% (k=5) of the residual, so v1's Q asked a different question from the one a Conv decoder poses. v1 also failed its own calibration arm (Q_k5 about 0.0028 against Conv's realised +0.007 and +0.014). **v2 was designed after v1's Q had been read.** It keeps v1's thresholds, but the design change was chosen knowing v1's result, and it is written down here for that reason. v1 files are kept unchanged (`v1/`, `results/`).

**What v2 measures.** The share of the frozen SAE's residual, in FVE units, that a ridge regression predicts from x at EARLIER positions only (never x_s), beyond what the same number of randomly drawn, further-back positions in the same window predict.
- `past3` = x_{s-1}, x_{s-2}, x_{s-3}; control `shuffle_only3` = 3 random positions at s-4 or earlier (no x_s).
- `past6` = x_{s-1..s-6} (the receptive span of a K=4 Conv encoder is s-6..s); control `shuffle_only6` = 6 random positions at s-4 or earlier.
- null: `other_only3` = x_{s-1..s-3} from a different, non-adjacent window of the same batch (windows permuted within a shard).
- `base`, `causal`, `noncausal` (which include x_s) are still computed so the v1 numbers can be reproduced; `base` gives "recovered by x_s alone". `future3` (x_{s+1..s+3}) is a diagnostic.
- Positions G' = 14..251, shards split by index mod 10 (9 = test, 8 = select, rest fit), penalty chosen per variant on the select shards, shard bootstrap over the test shards. Code: `headroom.py` (sha256 in every output), 7 tests including the must-fail ones.

**Primary quantity:** `Q' = FVE-gain(past3) - FVE-gain(shuffle_only3)` on the deduped 500M k=20 seed-0 dictionary. Secondary: `Q'6` (past6 over shuffle_only6).

**Harness gates (read first; if either fails nothing else is read):** (1) SAE FVE on G' within 0.005 of the stored FVE; (2) |explained(other_only3)| <= 0.002.

**Outcomes for the primary (same numbers as v1, assistant's defaults, unconfirmed by the user):**
- no headroom: upper bound of Q' < 0.005; headroom: lower bound of Q' >= 0.02; otherwise ambiguous; the interval half-width must be <= 0.002.

**Calibration check (what v1 failed; it decides what Q' may be used for).** Calibrate on the same quantity that gives the verdict, `Q'`, on each non-deduped 50M k=5 dictionary against its own realised gain. Conv K=4 beat BatchTopK at the same fresh codes by +0.0072 (M=16384) and +0.0144 (M=4096). `Q'6` is reported but does not count toward calibration.
- Q' within 1/2x to 2x of the realised gain (the bootstrap interval overlaps that band): calibration holds; both verdicts below stand.
- Upper bound of Q' below 1/2x the realised gain (undershoot, v1's case): the linear measure is too weak, so "headroom" can still be concluded but "no headroom" cannot.
- Lower bound of Q' above 2x the realised gain (overshoot): the past positions carry information about x_s that the dense readout uses but a sparse decoder cannot, so "no headroom" can still be concluded but "headroom" cannot.
- The two k=5 dictionaries are checked separately; if they disagree, calibration is "mixed" and neither verdict is concluded from the primary.
- If a verdict is not allowed, the next step is a small nonlinear readout (MLP) under its own frozen rule.
- Also reported next to Q': the gain of `past3` alone (explained share), against v1's `causal - base` (0.0018 at k=20, 0.0034 at k=5), to show how much of the past signal goes beyond what it carries about x_s.
- The k=20 bridge (non-deduped 50M k=20) is run for the Q'_k20 / Q'_k5 comparison on the same model.

**Controls.** The control for past-n draws at s-(n+1) or earlier (`shuffle_only3`: s-4 and earlier; `shuffle_only6`: s-7 and earlier), so it never overlaps the variant it is matched to.

**Runs:** deduped 500M k=20 seed 0 (primary); non-deduped 50M k=5 M=16384, k=5 M=4096, and k=20 (bridge). Outputs are written as `v2_*.json` (v1 files are not overwritten). Seeds 1 and 2 are not rerun (they matched seed 0 to five decimals in v1). Pass-1 Grams are saved with each output so later variants need no rerun.
