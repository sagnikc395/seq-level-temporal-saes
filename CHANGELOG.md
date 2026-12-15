# Changelog

One entry per merged pull request. Dates are merge dates; issue numbers refer to
the tracked work (— means the PR had no linked issue).

- Unreleased — — — Closed the manuscript: authors and a conclusion section, an abstract covering all four hypotheses with the AxBench control read against the shared-reader contrast, the Stage 2 generation-run inventory (55,440 completions, no judge scores, no saved H3 profile), and two corrected Stage 3 numbers (held-out FVE 0.875 vs 0.778 at 500M; the planted-motif count split by causal and non-causal arm). Rebuilt `paper/manuscript.pdf`. — Sagnik Chatterjee

- Unreleased — #30 — Added a short Stage 3 section to the main text of the manuscript (`paper/stage3.tex`): what was not run for H4, reconstruction at matched writes, and the exploratory results with their limits. — Deepesh Parpani

- Unreleased — #30 — Carried the 2026-12-13 Stage 3 pilot results into the talk and the writeup: two new slides (code budget versus kernel width, and what the kernels learned) using the budget and probe figures, a Stage 3 pilot appendix in the manuscript, and a rewritten status, results and open-disagreements section in `EXPLANATION.md`. — Sagnik Chatterjee

- Unreleased — #30 — Added the last three Stage 3 pilot results (the 4x-size Conv-SAE, the 4,096-atom BatchTopK control and the passage-source probe) and six rows to the pilot table. — Deepesh Parpani

- Unreleased — #30 — Added the Stage 3 pilot results of 2026-12-12 and 13 (rules, code, outputs and a verdict index), a table of 107 rescored dictionaries, and three figures on code budget, kernel width and structural probing. — Deepesh Parpani

- Unreleased — #37 — Brought the Stage 1 rewrite of PR #127 (strata, near-duplicates, calibration, behaviors table) onto main and added the token-order and context-correction subsections. — Deepesh Parpani

- Unreleased — #15 — Clarified the presentation's research question and experiment status and added the context-correction and sparse-probing results. — Sagnik Chatterjee

- Unreleased — — — Added reproducible Stage 1 and Stage 3 figures to the paper and slides and fixed the presentation separators. — Sagnik Chatterjee

- Unreleased — — — Post-experiment cleanup for review: moved the `git_sha: example` stage CSVs and the two dummy run directories out of `results/` into `tests/fixtures/results/`, so `results/` holds measured numbers only; deleted the dummy-derived `stage3/temporal_use.csv` and `effective_duration.png`; cut arm 7 (the never-implemented Conv-SAE kernel schedule, #24) with `steer/kernel_arm.py`, `analysis/check_k_consistency.py` and their tests; deleted the empty `measure/behaviors/rhyme.py` stub (#10) and the two Stage 2 figure scripts that plotted the unmeasured CSVs; removed the four superseded status files (`PENDING.md`, `TODO.md`, `FLOW.md`, `EXPERIMENTATION_RUN.md`) and a dated feedback note, leaving `WHERE_WE_ARE.md` and `README.md` as the status and the runbook. — Sagnik Chatterjee

- Unreleased — — — Added the 2026-12-12 exploratory side experiments (headroom, delimiter screen) under `docs/side_experiments/`, a sentence-structure probing test in which Conv features do worse than BatchTopK features, a warning not to quote the deduped CE-loss recovered values with its cause, and a guide to the COOK caches and trained SAEs with the two missing deduped-cache scripts. — Deepesh Parpani

- Unreleased — #21 — Implemented the α sweep and the success–coherence AUC (trapezoid of judge success over the shared α grid, normalised to [0,1]), with refusals for a single operating point, mismatched α grids, mismatched completion sets and a missing clean point; replaced the per-process `hash(layer)` seed in `tests/test_gap.py`; rewrote `PENDING.md` around running the remaining experiments on Unity. — Sagnik Chatterjee

- Unreleased — — — Moved shared Unity setup into the Slurm launchers and removed the root environment script. — Sagnik Chatterjee

- Unreleased — #105 — Backfilled the run ledger from available records and verified restoration of the compact GitHub evidence. — Sagnik Chatterjee

- Unreleased — #35 — Added the manuscript introduction, problem framing, and pre-registered hypotheses in the official ACL format. — Sagnik Chatterjee

- 2026-11-09 — — — Updated the ticket dependency graph and clarified Tinker credit scope. — Sagnik Chatterjee (PR #40)
- 2026-11-09 — — — Added the Ponytail review lifecycle to the repository. — Sagnik Chatterjee (PR #55)
- 2026-11-11 — #1 — Extended the activation fixture with token IDs and document boundaries. — Sagnik Chatterjee (PR #56)
- 2026-11-11 — #7–#16 — Added the Stage 1 measurement pipeline, datasets, gates and initial results. — Deepesh Parpani (PR #57)
- 2026-11-11 — #2 — Froze the behavior-record schema and added its validator. — Sagnik Chatterjee (PR #58)
- 2026-11-11 — #3 — Added the Pythia activation cache with provenance checks. — Sagnik Chatterjee (PR #59)
- 2026-11-11 — #4 — Trimmed the configs to the proposal’s scope. — Sagnik Chatterjee (PR #60)
- 2026-11-11 — #5 — Pre-registered thresholds and decision rules for H1–H4. — Sagnik Chatterjee (PR #61)
- 2026-11-11 — #6 — Froze stage CSV schemas and added stage table generation. — Sagnik Chatterjee (PR #62)
- 2026-11-11 — #43 — Added this changelog and the pull request checklist. — Harish Srinivasan
- 2026-11-13 — #48 — Pinned the Stage 2 judge and added offline weight staging and preflight checks. — Harish Srinivasan (PR #68)
- 2026-11-11 — — — Updated the Stage 1 results note, added the check-in notes, the Stage 1 raw results and exploratory checks (docs/stage1_evidence/), reading notes and the Persistent SAEs paper. — Deepesh Parpani (PR #63)
- 2026-11-24 — #42 — Added GitHub Actions checks for causality, K=1 identity, the example tables, and the full test suite. — Sagnik Chatterjee (PR #78)
- 2026-11-26 — #41 — Named the one position-index contract (p / s / G) and made both stages filter spans against it. — Sagnik Chatterjee (PR #85)
- 2026-11-26 — #45 — Pinned dataset and model provenance (repo, config, revision sha, split) in the cache manifest, copied it into every run's metrics.json, and made a mismatched `data.pin` refuse the cache at load. — Sagnik Chatterjee (PR #86)
- 2026-12-01 — #28 — Applied the saved global threshold in evaluation and added gates for causal inference and missing thresholds. — Sagnik Chatterjee (PR #123)
- Unreleased — #118 — Added audit-backed checksum overrides to the activation extraction CLI. — Sagnik Chatterjee
- Unreleased — — — Added the first Conv-SAE K=4 runs (18, both Pythia-160M models, 50M to 500M tokens, seeds 0–2), a BatchTopK baseline on the deduped model (9 runs) and nine single-seed diagnostics, with the comparison table. — Deepesh Parpani

- Unreleased — — — Added the BatchTopK and T-SAE baseline reproduction on Pythia-160M (18 runs at 50M, 150M and 500M tokens, seeds 0–2, run on COOK) with its deviations from the paper recipe, the COOK launchers, per-run metrics and FVE diagnostics. No `src/` changes. — Deepesh Parpani
- 2026-12-01 — #29 — Checked K=1 identity on the fixed-scale region `G` and exposed the trained-pair gate in the evaluation CLI. — Sagnik Chatterjee (PR #124)
- Unreleased — #29, #118 — Restored the standing checks on `main`: a synthetic fixture that needs a final read now pins the frozen input sha instead of using an audited override, and the audited-override path gained the provenance gate it shipped without. — Sagnik Chatterjee
- Unreleased — #31, #34 — Wrote `results/stage3/core.csv` from measured run metrics only, added the paired Conv-vs-BatchTopK contrast table, and added the Gemma-2-2B stretch config, its dimension assertion and its Unity job. — Sagnik Chatterjee
- Unreleased — #117 — Pinned Unity BLAS threads and required readable, explicit structural blacklists. — Sagnik Chatterjee
- Unreleased — #106 — Recorded the December 8 Stage 1 evidence snapshot, deferred claims, and remaining submission gates. — Sagnik Chatterjee
- Unreleased — #54 — Copied the three frozen files of every run off scratch at the end of the pipeline, recorded the purge policy and the durable path in `env.sh`, and gated the restore. — Sagnik Chatterjee
