# Steering test 5: test 4 on two more dictionary seeds. Frozen rule

Exploratory; does not test H2 or H4. Written after test 4 was read. Steering so far rests on one dictionary seed.

## What changes from test 4, and nothing else
- Conv `bt16k-conv4-s{1,2}-b500M-nd`, BatchTopK partners `bt16k-batchtopk-s{1,2}-b500M`. One run per seed.
- Features: 200 drawn with seed 2 from each dictionary's own eligible set (feature indices do not carry across dictionaries, so nothing is
  excluded).
- **Scored documents:** test 4's 64, so the dictionary is what changes. Bag slice, injection, targets, seven arms, nine strengths, budgets 0.002
  and 0.005, metric, bootstrap and Benjamini-Hochberg as in steer4/RULE.md.

## Read
Each dictionary is reported separately. A statement ("above `X`", "better than any one direction repeated", "token order matters") holds only if
it is met on **all three** dictionaries (seed 0 is test 4). Otherwise it is reported as differing between dictionaries.

**Scope.** This asks whether test 4's pattern holds across dictionary seeds. It cannot settle the `static_batchtopk` disagreement between tests 3
and 4 (different features and documents on one dictionary). Seed 0 is already level on `time_averaged` and `static_batchtopk`, so under the
all-three rule neither can come out "above"; only the above-statements for `static_tau0`, `shuffled_tau`, `static_profile` and `random_kernel`
can be confirmed or overturned.

**Predicted:** on seeds 1 and 2 above random, `static_tau0`, `shuffled_tau` and `static_profile`; level with `time_averaged` and
`static_batchtopk`; so the first claim is not met.
