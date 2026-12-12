# Headroom v2 result: no verdict, and "headroom" is ruled out

Rule: `HEADROOM_RULE_v2.md` (sha256 149b56c6...), frozen before any v2 number; designed after v1's Q had been read. Data: `results/v2_*.json`. 40 fit / 8 select / 30 test shards; shard-bootstrap intervals over the test shards only. `past3` = x_{s-1..s-3}; `shuffle_only3` = 3 random positions at s-4 or earlier; `Q' = gain(past3) - gain(shuffle_only3)` in FVE units. None of these regressions sees x_s.

## 1. Harness gates (read first): all pass
| dictionary | FVE diff from stored | null (other window) |
|---|---|---|
| dd 500M k=20 seed 0 | 0.0008 | +0.00002 |
| nd 50M k=5, M=16384 | 0.0013 | +0.00017 |
| nd 50M k=5, M=4096 | 0.0026 | +0.00017 |
| nd 50M k=20 | 0.0008 | +0.00003 |
Regression check on the timing run: the v1 variants reproduced v1's test error exactly.

## 2. Calibration (read second): both k=5 dictionaries OVERSHOOT
| dictionary | Q' [95%] | Conv K=4 realised gain | allowed band (1/2x to 2x) | Q' / gain |
|---|---|---|---|---|
| nd k=5, M=16384 | 0.0438 [0.0433, 0.0443] | 0.0072 | 0.0036 to 0.0144 | 6.1 |
| nd k=5, M=4096 | 0.0438 [0.0434, 0.0443] | 0.0144 | 0.0072 to 0.0288 | 3.0 |
Under the rule, **"headroom" cannot be concluded.** "No headroom" still could be.

## 3. Primary (read third): AMBIGUOUS
dd 500M k=20 seed 0: **Q' = 0.0084 [0.0083, 0.0086]**, half-width 0.0002. Upper bound above 0.005, lower bound below 0.02. Secondary Q'6 = 0.0087 [0.0085, 0.0088].

**Outcome: no verdict.** The only verdict this measure could still support was "no headroom", and the primary did not reach it.

Bridge (nd 50M k=20): Q' = 0.0126 [0.0125, 0.0128], 0.29x the k=5 value on the same model.

The rule's next step (a small nonlinear readout) is **skipped**: that clause was written for undershoot. A nonlinear dense readout can only predict more, so under overshoot it cannot settle anything.

## Exploratory notes (written after the numbers; none of this changes the outcome)
- **The past-position signal is mostly symmetric.** `future3` (x_{s+1..s+3}) explains 0.0084 against past3's 0.0104 at k=20 (81%), and 0.055 against 0.058 at k=5 (95%). That fits smooth activations carrying information about x_s, not directional motifs.
- **Most of what the past predicts is also in x_s.** v1's `causal - base` (what the past adds on top of x_s) is 0.0018 against past3's 0.0104 at k=20, and 0.0034 against 0.058 at k=5.
- **v1 and v2 bracket Conv's realised gain at k=5:** 0.0028 below it, 0.0438 above it. On the deduped k=20 dictionary the two designs give 0.0015 and 0.0084, both below the 0.02 headroom line. The bracket was measured on the non-deduped 50M model and may not carry over.
- **Q' does not track what separates the two k=5 dictionaries:** it is the same for both while Conv's gain differs 2x.
- **A weakness in the calibration band itself:** it treats Conv's realised gain as the size of the usable headroom, but whether Conv uses what is there was the question being asked. So "overshoot" can mean the dense readout over-credits, or that Conv under-uses. The data here do not separate the two.
- Dividing the k=20 Q' by the k=5 overshoot factor would give a number under 0.005. That is a rule invented after seeing the numbers and is **not** used.
