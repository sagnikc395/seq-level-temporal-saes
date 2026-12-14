# Steering test 4 (confirmation): result (job 10674). Rule: [RULE.md](RULE.md)

Exploratory; does not test H2 or H4. 200 new features, new documents, measure fixed beforehand. All gates passed.

**Verdict by the frozen rule:** steering is shown; "better than any one direction repeated" is **not** met; "token order matters" is **not** met.

| trajectory minus (mean of budgets 0.002, 0.005) | difference | |
|---|---|---|
| `random_kernel` | +2.97 [2.61, 3.30] | above |
| `shuffled_tau` (its own slices, reordered) | +1.33 [1.15, 1.53] | above |
| `static_tau0` (its first slice repeated) | +0.32 [0.14, 0.53] | above |
| `static_profile` (its average direction, its energy per offset) | +0.17 [0.07, 0.28] | above |
| `static_batchtopk` (nearest BatchTopK atom repeated) | +0.12 [-0.10, 0.35] | level |
| `time_averaged` (its average direction repeated) | -0.12 [-0.24, 0.02] | level |

- Prediction wrong on two arms: `static_batchtopk` came out level (test 3's reading had it below, +0.78), `static_profile` above.
- **Tests 3 and 4 disagree on `static_batchtopk`** on the same measure, with non-overlapping intervals: test 4's primary
  measure (mean of the two budgets) applied to test 3's data is +0.78 [0.49, 1.11], against +0.12 [-0.10, 0.35] here. The bootstrap resamples features only, with the 64 documents fixed, so
  the intervals understate the variation between samples.
- **The steering sentence:** the kernel steers; it beats its own first slice repeated and its own slices shuffled; it does not beat its own average
  direction repeated; against the nearest BatchTopK atom it was above in one sample and level in the other.
  Superseded by [../steer5/RESULT.md](../steer5/RESULT.md), which adds two more dictionary seeds.
- The targets come from the motif's own offsets, so beating the shuffled slices shows the slices carry offset-specific content, which is what the
  kernel was trained to do.
- The two arms it does not beat also cost less at equal strength (fixed strengths: fluency cost +0.0020 and +0.0021 higher for trajectory).
- Tests 1, 3 and 4 (the ones with a shuffled arm) have the kernel above its own shuffled slices on the ordered effect. On the pooled effect the two are nearly the same (-0.013
  here): the same tokens are promoted, but at the right offsets only in the learned order. Descriptive; it does not make the kernel better than
  one repeated direction.
