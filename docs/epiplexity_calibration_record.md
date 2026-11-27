# Epiplexity calibration record (#16): C0, C0′, C1, C2, C3
Computed with `src/stsae/measure/epiplexity.py` (sha256 d2c80de95760d977a6caf02280e1e2cc9b6802adc7b0885748863c9a5ae4aab8) under the frozen text
`docs/epiplexity_amendment_draft.md` v2 (sha256 73f61964551692cb7db197e598cce68e0cce7a07df57cab6f562cbe2e5463ee7). K=8, M=2048, k=2.5, 2000 steps, 8,192,000 tokens, GTX 1080 Ti.
Every run checked: 2000 steps, final tokens 8,192,000, warmup ends at step 101, mean effective_l0 in [19.72, 19.81].
Raw per-pair numbers: `docs/epiplexity_calibration_results.json`.

## Verdict (insensitivity rule): sensitive: frozen rho decides
Qualifying lambdas: []. No lambda has S2 >= 0.05 with rho < 0.10: rho and S2 move together at lambda 1.0 and 2.0. Frozen rho decides.

## C0 (as written): FAILED. C0′ (step-1 forward, <= 1e-6): PASS (7.65e-8). See the draft.
## C1 (iid Gaussian): FAILED as written
Pass was |rho_mean| < 0.02 and the 2-df interval contains 0. Observed mean +0.0881, interval [-0.0533, +0.2295]: interval condition passes, |mean| condition fails.
| pair | rho | S1 | S2 |
|---|---|---|---|
| 0 | +0.1285 | +0.1925 | +0.0017 |
| 1 | +0.1128 | +0.1818 | +0.0012 |
| 2 | +0.0230 | +0.0344 | +0.0004 |
| mean | +0.0881 | +0.1362 | +0.0011 |

Interpretation (not proven): the two arms are exchangeable by construction, so the true rho is 0 and this is sampling noise (per-pair SD about 0.056, se about 0.032 at n=3).
The |mean| < 0.02 criterion was fixed before the noise level was known; like C0 it was mis-specified. The frozen text gives a C1 failure no consequence, and none is added.

## C2 (planted motifs), per lambda
### lambda = 0.25
| pair | rho | S1 | S2 |
|---|---|---|---|
| 0 | +0.0432 | +0.0875 | +0.0114 |
| 1 | +0.0270 | +0.0194 | +0.0037 |
| 2 | -0.0199 | -0.1665 | +0.0250 |
| mean | +0.0167 | -0.0199 | +0.0133 |

### lambda = 0.5
| pair | rho | S1 | S2 |
|---|---|---|---|
| 0 | -0.0269 | -0.1381 | -0.0142 |
| 1 | +0.0507 | +0.0946 | +0.0231 |
| 2 | -0.0006 | -0.1008 | +0.0131 |
| mean | +0.0077 | -0.0481 | +0.0073 |

### lambda = 1.0
| pair | rho | S1 | S2 |
|---|---|---|---|
| 0 | +0.7760 | +1.9670 | +0.4355 |
| 1 | +0.8385 | +1.7930 | +0.3154 |
| 2 | +0.6298 | +1.5656 | +0.2350 |
| mean | +0.7481 | +1.7752 | +0.3286 |

### lambda = 2.0
| pair | rho | S1 | S2 |
|---|---|---|---|
| 0 | +1.7297 | +2.7153 | +0.8198 |
| 1 | +0.5202 | -0.0324 | +0.8154 |
| 2 | +0.7122 | +0.1042 | +0.7988 |
| mean | +0.9873 | +0.9290 | +0.8114 |

## lambda = 0 (no planting; descriptive)
| pair | rho | S1 | S2 |
|---|---|---|---|
| 0 | -0.0043 | -0.0603 | -0.0199 |
| 1 | -0.0122 | -0.1074 | +0.0036 |
| 2 | +0.0614 | +0.1241 | +0.0121 |
| mean | +0.0150 | -0.0145 | -0.0014 |

## C3a (shuffled, same seed, perm seed i vs i+100)
| pair | rho | S1 | S2 |
|---|---|---|---|
| 0 | -0.0079 | -0.0222 | -0.0046 |
| 1 | +0.0185 | +0.0639 | +0.0209 |
| 2 | -0.0202 | -0.0669 | -0.0006 |
| mean | -0.0032 | -0.0084 | +0.0052 |

## C3b (natural seed i vs i+3)
| pair | rho | S1 | S2 |
|---|---|---|---|
| 0 | -0.0187 | +0.1599 | -0.0586 |
| 1 | +0.0493 | +0.1525 | -0.0236 |
| 2 | +0.1216 | +0.2205 | -0.0000 |
| mean | +0.0507 | +0.1776 | -0.0274 |

## Limitations
Detection appears only at lambda >= 1.0 (motif vectors as large as the activations); the grid skips 0.5-1.0 where S2 jumps; AuxK cannot fire in an 8.2M-token run; per-pair noise SD of rho with no order effect: C3a about 0.02, C1 about 0.056, C3b about 0.07.

## Logs
- c1: epi-3034.out(natural,s0,p0), epi-3035.out(shuffled,s0,p0), epi-3036.out(natural,s1,p1), epi-3037.out(shuffled,s1,p1), epi-3038.out(natural,s2,p2), epi-3039.out(shuffled,s2,p2)
- c2_0.25: epi-3040.out(natural,s0,p0), epi-3041.out(shuffled,s0,p0), epi-3042.out(natural,s1,p1), epi-3043.out(shuffled,s1,p1), epi-3044.out(natural,s2,p2), epi-3045.out(shuffled,s2,p2)
- c2_0.5: epi-3046.out(natural,s0,p0), epi-3047.out(shuffled,s0,p0), epi-3048.out(natural,s1,p1), epi-3049.out(shuffled,s1,p1), epi-3050.out(natural,s2,p2), epi-3051.out(shuffled,s2,p2)
- c2_1.0: epi-3052.out(natural,s0,p0), epi-3053.out(shuffled,s0,p0), epi-3054.out(natural,s1,p1), epi-3055.out(shuffled,s1,p1), epi-3056.out(natural,s2,p2), epi-3057.out(shuffled,s2,p2)
- c2_2.0: epi-3058.out(natural,s0,p0), epi-3059.out(shuffled,s0,p0), epi-3060.out(natural,s1,p1), epi-3061.out(shuffled,s1,p1), epi-3062.out(natural,s2,p2), epi-3063.out(shuffled,s2,p2)
- l0: epi-3064.out(natural,s0,p0), epi-3065.out(natural,s1,p1), epi-3066.out(natural,s2,p2), epi-3067.out(natural,s3,p3), epi-3068.out(natural,s4,p4), epi-3069.out(natural,s5,p5), epi-3070.out(shuffled,s0,p0), epi-3071.out(shuffled,s0,p100), epi-3072.out(shuffled,s1,p1), epi-3073.out(shuffled,s1,p101), epi-3074.out(shuffled,s2,p2), epi-3075.out(shuffled,s2,p102)
