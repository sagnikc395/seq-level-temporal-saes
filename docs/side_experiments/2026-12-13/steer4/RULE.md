# Steering test 4: confirmation of test 3's post-hoc reading, measure fixed beforehand. Frozen rule

Exploratory; does not test H2 or H4. **The measure and both budgets were chosen after reading test 3.** Features and scored documents are new.

## Setup (as steer3/RULE.md unless stated)
- **Features:** 200 drawn with seed 2 from the 306 eligible atoms used in neither test 1 nor test 3. **Documents:** the 64 after test 3's.
- Same seven arms, nine strengths, injection, targets, ordered effect and fluency cost.

## Primary metric
For each arm, take the mean over features of fluency cost and ordered effect at each g, plus (0, 0), linear in between, cost made
non-decreasing. Its score at budget c is the **largest ordered effect among strengths whose cost is at most c**, for c = 0.002 and 0.005,
averaged over the two. trajectory minus each other arm; 10,000 bootstrap resamples of features (seed 42), strength re-chosen in each;
Benjamini-Hochberg over the six. "Above": positive, 95% interval excluding zero, BH-adjusted p < 0.05.

## What may be said
- Not above `random_kernel`: no steering shown, nothing else read as a win.
- "The kernel steers better than any one direction repeated" only if above **all of** `static_tau0`, `time_averaged`, `static_profile`,
  `static_batchtopk`.
- "Token order matters" only if that holds **and** it is above `shuffled_tau`.
- Single comparisons are reported as they come ("above X, level with Y"). This result, not test 3's frozen verdict, is the steering sentence
  for the report; test 3 is reported beside it.
- Descriptive: per-budget and peak differences; test 1's fixed-strength rows, including the pooled effect (test 3: the trajectory led on the
  ordered effect and trailed `time_averaged` and `static_profile` on the pooled one).

## Gates
Test 3's, with: every already-used atom still eligible and none reused. `--selftest` checks the budget reading against curves with a known answer.

**Already computed before freezing:** this exact primary on test 3's data: not above `time_averaged` (+0.15 [-0.10, 0.47]) or `static_profile`
(+0.16 [-0.06, 0.47]); above `static_tau0`, `static_batchtopk`, `shuffled_tau`, `random_kernel`.

**Predicted:** above random, `static_tau0`, `static_batchtopk` and `shuffled_tau`; level with `time_averaged` and `static_profile`; so the first
claim is not met.
