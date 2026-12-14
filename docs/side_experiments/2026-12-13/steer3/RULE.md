# Steering test 3: the kernel against one-direction arms at equal fluency cost, on untouched features. Frozen rule

Exploratory; does not test H2 or H4. **Designed after reading test 1 and follow-ups A and B**, where no claim was met and a post-hoc look at B
suggested the arms are level at equal disruption (the kernel pushes more gently at equal norm, so fixed strengths compare unlike amounts of
damage). Features and scored documents are new; the question was chosen knowing the earlier results.

## Setup (as steer/RULE.md unless stated)
- Same dictionaries, text, bag slice, targets, injection position and ordered-effect metric as test 1.
- **Features:** 200 drawn with seed 1 from the eligible atoms test 1 did not sample (706 eligible, 506 left). **Scored documents:** the 64 after
  test 1's 64. B reused test 1's first 100 atoms; A's Conv partners may include some of the new atoms (different targets there).
- **Arms (7):** test 1's six, plus `static_profile`: the motif's time-averaged direction at every offset, with the kernel's own norm at each
  offset. Same total norm in all arms.
- **Strengths:** g in {0.5, 1, 1.5, 2, 3, 4, 6, 8, 12}.

## Primary metric
For each arm, the mean over features of fluency cost and ordered effect at each g, plus (0, 0). The effect at fluency cost c is read by linear
interpolation along that curve (cost made non-decreasing in g), for c in {0.002, 0.005, 0.010} nats, and averaged over the three. A level some
arm never reaches (in the estimate or in any resample) is dropped for all arms and said so. If no level is reached by every arm in every
resample, no matched comparison is possible; this is reported and the fixed-strength rows are descriptive only. The three levels were chosen
knowing test 1's fluency range: 0.002-0.010 nats is roughly g = 1 to 4 there, where `static_tau0` was level with or above the trajectory;
test 1's lead came from g = 8, where the repeated arms collapsed. 95% interval: 10,000 bootstrap resamples of
features (seed 42), the whole interpolation redone in each. Benjamini-Hochberg over the six comparisons (trajectory against each other arm).
"Above" means: difference positive, interval excluding zero, BH-adjusted p < 0.05.

## What may be said
- Not above `random_kernel`: no steering is shown and nothing else is read as a win.
- "The kernel steers better than a repeated single direction" only if trajectory is above **both** `static_tau0` and `static_batchtopk`.
- "The kernel's token order matters for steering" only if trajectory is above **both** `static_profile` and `shuffled_tau`.
- The first claim without the second is attributed to where the energy sits across the four positions, not to the kernel's direction changing
  or its token order.
- An arm above trajectory is reported just as plainly. Otherwise: no advantage shown.
- Test 1's fixed-strength comparisons are also computed on the new atoms, as a replication check; they decide nothing here.

## Gates
Test 1's gates 1-5 unchanged, plus: every test-1 atom is still eligible, and the new atoms share none with test 1's (both sizes printed). `--selftest` checks the
interpolation against curves with a known answer.

**Predicted** (guess): above random; not above `static_profile`; no claim met. Test 1's lead over `static_batchtopk` leaned on the Conv motif
having chosen the targets, which is also true here.
