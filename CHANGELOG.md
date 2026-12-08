# Changelog

One entry per merged pull request. Dates are merge dates; issue numbers refer to
the tracked work (— means the PR had no linked issue).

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
- 2026-12-01 — #33 — Added the export of a run's decoder kernels for Stage 2 arm 7 (schema half). — Deepesh Parpani (PR #95)
- 2026-12-03 — #10 — Added the AxBench negative control and its single reading. — Deepesh Parpani (PR #94)
- Unreleased — #29 — Checked K=1 identity on the fixed-scale region `G` and exposed the trained-pair gate in the evaluation CLI. — Sagnik Chatterjee
- Unreleased — #96, #47 — Added the fresh Pythia replication (scripts, paired analysis, saved results, analysis plan and run records) and the draft Stage 1 section, and removed the PROPOSED marker from the borderline rule. — Deepesh Parpani
- Unreleased — #97, #98, #99, #37 — Added the strata, near-duplicate, calibration and main-table scripts and the Stage 1 section draft built from them. — Deepesh Parpani
