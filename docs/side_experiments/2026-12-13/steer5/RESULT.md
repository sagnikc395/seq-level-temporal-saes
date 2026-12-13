# Steering test 5: test 4 on dictionary seeds 1 and 2 (jobs 10676, 10677). Rule: [RULE.md](RULE.md)

Exploratory. Same documents, arms, budgets and measure as test 4. All gates passed. trajectory minus arm, mean of the two budgets:

| arm | seed 0 (test 4) | seed 1 | seed 2 | all three above? |
|---|---|---|---|---|
| `random_kernel` | +2.97 [2.61, 3.30] | +3.89 [3.01, 5.41] | +3.20 [2.89, 3.52] | **yes** |
| `shuffled_tau` | +1.33 [1.15, 1.53] | +1.57 [1.27, 1.98] | +1.23 [1.06, 1.43] | **yes** |
| `static_tau0` | +0.32 [0.14, 0.53] | -0.37 [-1.74, 0.44] | +0.26 [0.07, 0.47] | no |
| `static_profile` | +0.17 [0.07, 0.28] | -0.30 [-1.22, 0.15] | +0.13 [0.02, 0.25] | no |
| `static_batchtopk` | +0.12 [-0.10, 0.35] | -0.08 [-1.43, 0.73] | +0.38 [0.16, 0.61] | no |
| `time_averaged` | -0.12 [-0.24, 0.02] | **-0.69 [-1.82, -0.06]** | **-0.22 [-0.37, -0.07]** | no |

**By the frozen rule, across three dictionaries:** the kernels steer, and they beat their own slices shuffled. Neither "better than any one
direction repeated" nor "token order matters" holds on any dictionary. Repeating the kernel's own average direction was never below the kernel,
and was above it on seeds 1 and 2. The comparisons with `static_tau0`, `static_profile` and `static_batchtopk` differ between dictionaries.

Predictions for seeds 1 and 2 were partly wrong (`static_tau0` and `static_profile` level on seed 1, `time_averaged` above on both,
`static_batchtopk` below the kernel on seed 2).

**Post hoc, not used above.** Seed 1's wide intervals come from one feature (475) with a peak effect of 208 against a median of 3.8. Without it
([posthoc_outlier.py](posthoc_outlier.py)): `static_tau0` +0.24 [0.00, 0.51], `static_profile` +0.05 [-0.04, 0.17], `static_batchtopk` +0.51
[0.24, 0.81], `time_averaged` -0.18 [-0.31, -0.02]. The reading against the average direction does not depend on that feature.
