# #96: fresh Pythia replication, expected vs observed

Checked on 2026-12-08, on `origin/main` at `1925e31` plus cherry-picks of `224839d` (replication) and `1051445` (draft section). The #12/#13 commits on the old branch are not included; they are already on `main`.

| Condition | Expected | Observed | Result |
|---|---|---|---|
| Content | the #92 content without the #12/#13 half | two cherry-picks, no conflicts; `results/`, `PREREGISTRATION.md` and `docs/stage1_results.md` are unchanged | PASS |
| Commit order in git: plan, test read, analysis | legible in the history | `224839d` holds the freeze note, the code and the results together, committed 3 h 21 min after the read | FAIL (see below) |
| Freeze note sha256 | file equals the value in the test-read record | both `ac43d271a765f69b5502748e247601bdaa50c81f67830613f17ed3d33a91d76c` | PASS |
| Drive command | `uv sync --extra dev`, fixture, `pytest -q` | with `--extra dev` alone, 18 test files fail to import (`scipy` is missing, as it would be on `main`) | FAIL as written |
| Full suite, CI's install (`--extra dev --extra eval --extra cluster`) | all pass | 557 passed, 47 skipped, 0 failed | PASS |
| Standing gates and the five named test files | pass | 46 passed, 0 skipped | PASS |
| `results/stage1/gap.csv` | unchanged from the PR #93 rows | no diff under `results/` | PASS |
| Known answer | shared − separate +0.0177 [.0084, .0270]; shared − single +0.0597 [.0452, .0738] | re-running `workshop_paired` on the committed `test_metadata.json` and the fresh data file reproduces `paired.json` exactly, strata included. `workshop_numbers.py` writes the same values rounded to three places | PASS |
| Sign-off on the freeze note | Sagnik and Harish | neither has | PENDING |
| Leads and reviewers table (from #103) | confirmed or amended | not done | PENDING |

## Which code the test read used

The read ran from a COOK checkout at `f5f67f1` with the workshop files copied in, not from a commit. On 2026-12-08 its `src/` matched `f5f67f1` except `axbench_control.py`, which the scoring job does not import.

- The four workshop scripts, their five job files, `probes.py`, `features.py` and the freeze note are byte-identical to `224839d` (hashes in `cook_file_times.txt`).
- `run_behavior.py` is not: the read used the `f5f67f1` version, and `main` has changed it since. On the fresh data file, `load_behavior_dataset` returns identical records, splits, clusters and metadata under `f5f67f1` and under `main` at `1925e31`.
- The probes were not refit on `main`. The known-answer check covers the paired analysis of the saved scores only.

The commits here are cherry-picks with unchanged patches (same `git patch-id`): `224839d` is `73f9eb4`, and `1051445` is `1fb979f`.

## Order of events, 2026-11-29 (UTC)

| Time | Event | Source |
|---|---|---|
| 22:44 | fresh data built | COOK job log and file times |
| 22:49–22:52 | fit and select run; it prints no AUROC | job 3830 log |
| 23:08:38 | `workshop_paired.py` written; the committed file is identical to this first version | the author's local session log (not in this repository) |
| 23:11:44 | freeze note arrives on COOK | file birth time |
| 23:11:49 | scoring job 3834 starts | job log birth time |
| 23:14:22 | test split read | `TEST_READ.txt`; `wsscore-3834.out.txt` records the note's sha256 |
| 23:14:39 | paired analysis first run | the same local session log |
| 2026-11-30 02:35 | `224839d` committed | git |

COOK file times come from the file server and run about 3 s behind the compute node's clock in `TEST_READ`.

The freeze note says the scoring and analysis code had an advisor review. The local session log records that review starting at 23:09:04 UTC, before the note reached COOK; it was an AI review, not a co-author's. The model revision in the scoring record matches the one in the activation extraction record on COOK.

## What this does and does not show

- It supports that the analysis plan and the analysis code were fixed before the test split was read.
- It is weaker than a commit made before the read. File times and a local log can be altered, and the Slurm accounting database was unreachable on 2026-12-08, so there is no `sacct` record here.
- No co-author reviewed the plan before the read. A sign-off now is a review after the read.
- So we call this a pre-specified analysis plan, not a pre-registration. The history was not rewritten to look like three ordered commits.

## Ponytail pre-review

Covered the new scripts, job files, source, tests, freeze note and draft section; the saved result files were checked by hash and by recompute, not read line by line.

1. Must fix, fixed: the draft section said no negative control was run. It now says AxBench is not yet reported there.
2. Must fix, marked and left for #37 and #98: the calibration paragraph says the contrast is "clearly negative" when directions differ by position (-0.049), but it is -0.050 with signal at one position and no window gain. A `TODO(#37)` comment sits above the sentence.
3. Should fix, left: the guard in `workshop_score.py` and the record join and strata in `workshop_paired.analyse` have no test. The read has already happened, and the strata reproduce `paired.json`. The label join is not tested by that.

4. Must fix, left for #98: the `twodir` 0.03 row of `calibration_cells.csv` pools shards s1 to s3 with a one-repeat smoke file and a two-repeat test shard from 2026-11-11 (`calib_B_twodir_0.03.json`, `..._s99.json`). The smoke file has no oracle value, hence the `nan`. s1 to s3 alone give 12 directions, 48 repeats, oracle 0.0307, G -0.0078, shared - separate -0.0452; the row shows -0.0038 and -0.0485. The CSV also uses three shards that are only on COOK. #98 replaces this table, so do not quote it or the draft's calibration table.
5. Must fix, withheld: a second review found the whole calibration subsection unsupported, and the section on a null gap depends on it. Both are inside `\iffalse` in `paper/stage1.tex` until #98 and #37 replace them.

The code is left as it ran. The docstrings of `workshop_paired.py` and `workshop_score.py` name `docs/workshop_analysis_freeze_draft.md`; the file is `docs/workshop_analysis_freeze.md`. `analysis/figures/workshop_calibration.py` reads calibration shards that are on COOK and not in this repository (#98).
