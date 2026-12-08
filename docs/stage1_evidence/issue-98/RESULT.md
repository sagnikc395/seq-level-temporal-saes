# #98: planted-gain calibration summary

Rules were committed first, in [`../rules_97_98.md`](../rules_97_98.md). Command: `uv run python analysis/workshop_tables.py`.

`calibration_summary.csv` is the headline table; `calibration_summary_nov11_only.csv` uses only the first batch of shards. This replaces `docs/workshop_results/calibration_cells.csv`, which stays as it was at the test read.

Every contrast here is shared − separate. The archived files store `S = separate − shared`, the opposite sign.

## What the plants are

Labels are planted in layer-8 activations of the **original** sample. Readers are fit on its fit split and scored on its select split. G here is the separate-weight reader minus the single reader chosen by fit cross-validation, with no control probe, so it is related to the registered G but is not the same statistic.

| Planting | Gain | Directions | Oracle gain | G | shared − separate |
|---|---|---|---|---|---|
| signal at one position, no window gain | 0 | 8 | 0.000 | −0.031 | −0.035 |
| one direction at all four positions | 0.015 | 8 | 0.018 | −0.011 | −0.006 |
| | 0.03 | 12 | 0.032 | +0.001 | +0.001 |
| | 0.05 | 12 | 0.054 | +0.016 | +0.010 |
| two directions at two positions | 0.015 | 8 | 0.016 | −0.014 | −0.041 |
| | 0.03 | 12 | 0.031 | −0.008 | −0.045 |
| | 0.05 | 12 | 0.051 | +0.011 | −0.049 |

`avgdir` (one fixed direction, so no spread across directions) and the nonlinear `xor` plant are in the CSV, apart from the headline. All target gains were attainable and every fit converged.

- G is already negative with no window gain, and rises as the planted gain rises. The cause of the starting offset is not known. It did not shrink between 500 and 2,000 fit records (`lc_out/`).
- shared − separate was negative for every planted direction in the one-position and two-direction cells, and for `avgdir`.
- With one direction at all positions, cell means run from −0.006 to +0.010; single directions reach +0.031.
- The real values (+0.016 original, +0.018 fresh) are above every cell mean, though not above every single direction.
- `avgdir` at 0.05 still reads −0.003. The plant weights position 0 more than the others, but without the achieved weight (#115, not run) this is not an explanation we can claim.

## The `nan` cell

`calibration_cells.csv` has no oracle value for `twodir` 0.03 because it pooled the 48 repeats of shards s1 to s3 with `calib_B_twodir_0.03.json` (1 repeat, older format without that field) and `..._s99.json` (2 repeats). Both are excluded here. With s1 to s3 the cell is oracle 0.031, G −0.008, shared − separate −0.045.

## Newer shards

`avg_0_s1`, `avg_0.015_s1` and `twodir_0.015_s1` were run on 2026-11-29 (jobs 3818 to 3820; logs and hashes beside them). Rerunning repeats 0 and 1 of `avg_0_s0` on 2026-12-08 (job 6764) with the same `calib.py` matched the archived values exactly, so they are included.

## Gate

| Condition | Observed | Result |
|---|---|---|
| Every cell in `calib_out/` summarised or excluded with a reason | `twodir_0_s0` excluded as identical to `avg_0_s0`; all others summarised | PASS |
| Reproduces `calib_summary.json` where they overlap | all 12 cells, from the first-batch shards | PASS |
| No-gain cells inside −0.016 to −0.027 | −0.027398 from the first batch is just outside; −0.031 with the newer shard | **FAILED as written** |
| One cell recomputed by hand | `avg_0.05_s1` repeat 0: G from its AUROCs equals the stored G | PASS |
| `tests/test_calib_planted.py` | see the full-suite line in #99's result | PASS |
| Pooling `avgdir`, or treating repeats as independent, is refused | separate cells by construction; the unit is the direction | PASS |

## Fit-size values quoted in the section
Outside the shard inclusion rule above (n_fit is not 0): `diagnostics/lc_out/lc_avgdir_0_n{500,1000}_s{11,12}.json`, class-mean direction, no planted gain. G = -0.008 at 500 and -0.011 at 1,000 fit records, against -0.016 on the full fit split of 2,000. `calib.py` counts `--n-fit` in records, in whole documents.
