# Headroom result (rule HEADROOM_RULE.md sha256 57f45a52..., frozen before any Q was read)

Data: `results/*.json` (copied from COOK `~/stsae_base/headroom/`). 40 fit / 8 select / 30 test shards; positions G' = 14..251; ridge penalty chosen per variant on the select shards. Intervals are shard bootstrap over the 30 test shards only (they do not include fitting variability and the SAE residual is in-sample).

## Harness gates (read first): all pass
| dictionary | SAE FVE on G' | stored FVE | diff | other-window dFVE |
|---|---|---|---|---|
| dd 500M k=20 seed 0 | 0.8936 | 0.8944 | 0.0008 | +0.00000 |
| dd 500M k=20 seed 1 | 0.8937 | 0.8949 | 0.0013 | -0.00000 |
| dd 500M k=20 seed 2 | 0.8937 | 0.8947 | 0.0010 | -0.00000 |
| nd 50M k=5, M=16384 | 0.7274 | 0.7261 | 0.0013 | +0.00001 |
| nd 50M k=5, M=4096 | 0.7215 | 0.7189 | 0.0026 | +0.00001 |

## Q = dFVE_causal - dFVE_shuffle_past (FVE units)
| dictionary | residual (1 - FVE) | dFVE causal | non-causal | shuffle_past | **Q** [95%] | Q / residual |
|---|---|---|---|---|---|---|
| dd 500M k=20 seed 0 (**primary**) | 0.1064 | 0.00184 | 0.00141 | 0.00033 | **0.00151** [0.00148, 0.00154] | 1.4% |
| dd 500M k=20 seed 1 | 0.1063 | 0.00183 | 0.00141 | 0.00032 | 0.00151 [0.00148, 0.00153] | 1.4% |
| dd 500M k=20 seed 2 | 0.1063 | 0.00183 | 0.00141 | 0.00032 | 0.00151 [0.00148, 0.00153] | 1.4% |
| nd 50M k=5, M=16384 | 0.2726 | 0.00343 | 0.00301 | 0.00059 | 0.00284 [0.00279, 0.00288] | 1.0% |
| nd 50M k=5, M=4096 | 0.2785 | 0.00332 | 0.00294 | 0.00060 | 0.00272 [0.00267, 0.00276] | 1.0% |

## What the regression with x_s already explains (omitted from the first write-up; the spec asked for it)
| dictionary | residual | left after regressing r on x_s alone | recovered by x_s alone |
|---|---|---|---|
| dd 500M k=20 seed 0 | 0.1064 | 0.0651 | 0.0414 (39% of the residual) |
| dd 500M k=20 seed 1 | 0.1063 | 0.0648 | 0.0415 (39%) |
| dd 500M k=20 seed 2 | 0.1063 | 0.0648 | 0.0415 (39%) |
| nd 50M k=5, M=16384 | 0.2726 | 0.0740 | 0.1986 (73%) |
| nd 50M k=5, M=4096 | 0.2785 | 0.0726 | 0.2059 (74%) |
Most of a sparse SAE's error is linearly recoverable from the current position: it is a sparsity cost, not missing information. That is a finding on its own.

## Reading (order matters; revised after the advisor's review)
1. **Harness gates pass** on all five dictionaries (table above).
2. **The primary Q is small**: 0.00151 [0.00148, 0.00154], upper bound below the 0.005 line, and all three seeds agree.
3. **But the measurement failed its own calibration check, so Q is not a valid guide and the rule's "no headroom" outcome is NOT the conclusion.** The spec called the k=5 arm "the measurement's known answer on real data": Conv K=4 realised +0.0072 and +0.0144 FVE over BatchTopK at the same fresh codes, and the linear measure gives `Q_k5` = 0.0028 and 0.0027, 2.5x to 5x too small. The measure misses most of a gain we know exists.
4. **Cause (design flaw, found in review; the earlier advisor pass on the spec missed it).** The regression gives the current position `x_s` to every variant. Since `r_s = x_s - x_hat_s`, a linear map from `x_s` already removes the part of the error that is linear in `x_s` (39% at k=20, 73% at k=5). `Q` then asks whether earlier positions predict the remaining sparse-coding remainder, which is not what a Conv decoder can use: tap tau writes into position s from a code computed at s - tau, with no access to `x_s`. A second mismatch: Conv K=4's output at s depends on inputs from s-6 to s, not s-3 to s.
5. **Other observations (unchanged):** the non-causal variant gains less than the causal one at every k; random earlier positions carry about a fifth of the causal gain.
6. **Status:** no conclusion about headroom yet. A corrected, past-only measurement is specified in `HEADROOM_RULE_v2.md`; it has since been run, see `RESULT_v2.md`. The old-design bridge job for k=20 (10512) is cancelled.
