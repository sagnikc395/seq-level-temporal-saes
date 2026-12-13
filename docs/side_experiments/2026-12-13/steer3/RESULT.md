# Steering test 3: result (job 10673). Rule: [RULE.md](RULE.md)

Exploratory; does not test H2 or H4. Designed after tests 1, A and B. 200 untouched features, untouched documents. All gates passed.

## Under the frozen rule: both claims are met (the registered result of this test)
Level 0.010 was not reached by every arm and was dropped; levels 0.002 and 0.005 kept. trajectory minus arm on the ordered effect:
`static_tau0` +0.650 [0.355, 1.064], `static_batchtopk` +1.889 [1.089, 3.299], `static_profile` +0.623 [0.327, 1.278], `shuffled_tau` +1.407
[1.117, 1.773], `time_averaged` +0.896 [0.385, 1.735], `random_kernel` +2.939 [2.535, 3.435]; all BH p 0.0002.

## Post hoc, written after reading it: that reading of "equal damage" penalises arms that have already peaked
The effect rises and then falls with strength. "Effect at cost c" reads each arm at the strength where it first reaches cost c. `static_profile`
and `time_averaged` peak near g = 2 (cost about 0.003) and only reach cost 0.005 near g = 4, past their peak, where the trajectory is still
rising. A user would not pick a strength that costs more and does less. Best effect **within** a budget ([posthoc_budget.py](posthoc_budget.py),
[output](posthoc_budget.txt)):

| trajectory minus | budget 0.002 | budget 0.005 | peak, any cost |
|---|---|---|---|
| `time_averaged` | +0.29 [0.02, 0.58] | +0.01 [-0.28, 0.46] | +0.06 [-0.27, 0.64] |
| `static_profile` | -0.09 [-0.30, 0.16] | +0.40 [0.14, 0.84] | +0.46 [0.15, 0.99] |
| `static_tau0` | +0.31 [0.11, 0.55] | +0.39 [0.13, 0.71] | +0.45 [0.14, 0.85] |
| `static_batchtopk` | +0.80 [0.47, 1.14] | +0.75 [0.44, 1.18] | +0.81 [0.45, 1.31] |
| `shuffled_tau` | +1.30 [1.07, 1.58] | +1.42 [1.09, 1.91] | +1.48 [1.09, 2.07] |

- **Holds under both readings:** the kernel beats one slice of itself repeated, the nearest BatchTopK atom repeated, and its own slices shuffled.
- **Does not hold:** it does not beat repeating its own average direction, which reaches the same peak at lower cost.
- "Token order matters" is not claimed from this test.
- The damage measure covers positions after the injection (P+4 to P+35) only, not the four injected positions.

## Replication of test 1 (its five strengths, new features)
Ordered effect, trajectory minus: `static_tau0` +1.52, `static_batchtopk` +2.00, `time_averaged` +1.21, `static_profile` +0.75, `shuffled_tau`
+1.45. Fluency cost against `static_tau0` +0.0008 [0.0004, 0.0012], wholly above zero, so test 1's rule fails again. Pooled effect: behind
`time_averaged` (-0.24 [-0.40, -0.08]) and `static_profile` (-0.35 [-0.50, -0.20]).

A confirmation with the budget measure fixed beforehand: [../steer4/RULE.md](../steer4/RULE.md).

Test 4's primary (mean of the two budgets), applied to this test's data as a check: not above `static_profile` (+0.16 [-0.06, 0.47]) or
`time_averaged` (+0.15 [-0.10, 0.47]); above `static_tau0`, `static_batchtopk`, `shuffled_tau`, `random_kernel`.
