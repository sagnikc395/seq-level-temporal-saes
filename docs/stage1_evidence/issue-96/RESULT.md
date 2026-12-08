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

The read ran from a COOK checkout at `f5f67f1` with the workshop files copied in, not from a commit. The four workshop scripts, their five job files, `probes.py` and the freeze note on COOK are byte-identical to `224839d` (hashes in `cook_file_times.txt`).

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

## What this does and does not show

- It supports that the analysis plan and the analysis code were fixed before the test split was read.
- It is weaker than a commit made before the read. File times and a local log can be altered, and the Slurm accounting database was unreachable on 2026-12-08, so there is no `sacct` record here.
- No co-author reviewed the plan before the read. A sign-off now is a review after the read.
- So we call this a pre-specified analysis plan, not a pre-registration. The history was not rewritten to look like three ordered commits.

## Noted in review, not changed

The code is left as it ran. The docstrings of `workshop_paired.py` and `workshop_score.py` name `docs/workshop_analysis_freeze_draft.md`; the file is `docs/workshop_analysis_freeze.md`. `analysis/figures/workshop_calibration.py` reads calibration shards that are on COOK and not in this repository (#98).
