# Stage 1 (measurement) evidence

This folder holds the raw outputs of the first probing experiment and the exploratory checks run on it, so the numbers in `docs/stage1_results.md` can be traced to files. It lives under `docs/` because `.gitignore` keeps everything but the stage CSVs out of `results/stage1/`. `results/stage1/gap.csv`, `epiplexity.csv` and `context_correction.csv` now hold the measured rows these files summarize (the schema examples live under `tests/fixtures/results/`).

## Raw results (`raw/`)

| File | Model | Run id |
|---|---|---|
| `gap_A_v1_20261109.json` | `EleutherAI/pythia-160m` @ `50f5173d` (standard) | `v1_20261109` |
| `gap_B_v1_20261109_dd.json` | `EleutherAI/pythia-160m-deduped` @ `582159a2` | `v1_20261109_dd` |

- Produced by the Stage 1 pipeline merged in PR #57 (code at `f5f67f1`), with the locked settings in `configs/stage1/FREEZE.yaml` (A) and `FREEZE.deduped.yaml` (B). Seed 20261111, 10,000 bootstrap resamples, each test set read once.
- Both models use the same test items, so they are a robustness check, not independent replications. They are never pooled.
- Each file holds, per behavior (structural, entities, language switch): the K=4 gap `G`, the secondary gap `S`, the layer-8 gap `D_L8`, the best single probe, intervals and Holm-corrected p-values, and the verdict text. Both say `h1_status: inconclusive`. Structural: A +0.0287, B +0.0181 (both below the 0.03 bar). Entities is excluded at the ceiling (best single probe 0.975 / 0.973). Language switch is descriptive only.
- The `c_at_edge` flag in these files comes from the layer-0 sanity probes, not from the layer-8 numbers that decide the result.

### AxBench control (#10), read once on 2026-11-30

| File | What it is |
|---|---|
| `axbench_control_v3_20261130.json` | The control reading: `G`, `D_L8`, `D_L0`, `S`, best single probe and the reading, from `control_arm.py` |
| `axbench_final_metrics_v3_20261130.json` | `metrics.json` of the final run. Its `git_commit` (219e3d7) is the extraction commit, inherited from the activation manifest; the scoring commit was 0b7cb8e (see the logs) |
| `axbench_concept_v3.audit.json` | The builder's audit of the frozen v3 set: control and donor concepts, length AUROC (overall and by split), records and clusters per split, the jsonl sha256 |
| `axbench_cook_logs_v3_20261130.txt` | The four COOK job logs (extract 3984, prep 3994 and 3996, final 4005), the `TEST_READ` ledger and the sha256 of the run artifacts. Shows the tokenizer check, both reproduction lines, the per-probe `converged` and `c_at_edge` flags and the start and end times |

## Exploratory checks (`diagnostics/`)

All exploratory. None changes the verdict or the 0.03 bar. Scripts import `stsae.measure` and were run on the cluster against the saved run folders (the `.sbatch` files show how); two lines were edited when moving them here (a docstring wording change in `calib.py` and the input directory in `recompute.py`, now a command-line argument).

| What | Files | Reading |
|---|---|---|
| Independent recomputation of every reported gap from the saved test scores (own AUROC and bootstrap) | `recompute.py`, `recompute_output.txt` | Reproduces every gap |
| Per-position class-direction similarity, fit split only | `dir_sim*.py`, `dir_sim*_A/B.json` | Structural: one direction at every offset; entities: the direction changes with offset |
| Planted-gain calibration of the pipeline on real activations (pipeline B, hook 9, structural activations; planted types `twodir`, `avg`, `avgdir`, `xor`) | `calib.py`, `calib_aggregate.py`, `calib.sbatch`, `calib_out/` | With no gain planted it reads about -0.016 to -0.027; under the frozen rule (p < 0.025) a planted 0.03 gain passes 0% to 21% of the time and a planted 0.05 gain 10% to 77% |
| Learning curve for the calibration at 500, 1,000 and 2,000 training records | `calib_lc.sbatch`, `lc_out/` | The under-reading does not shrink with more data in this range; cause unknown |

`calib_out/calib_summary.json` aggregates the calibration runs. The 2,000-record point comes from the calibration runs, not the learning-curve jobs.

## Not in this folder

- The behavior datasets themselves. The five frozen `.jsonl` files are still gitignored; they ship as `stage1_frozen_datasets.zip` at the repo root, with `SHA256SUMS` beside it. Unzip at the root to put them back under `data/behaviors/`, then `shasum -a 256 -c SHA256SUMS`. The builders and the pinned checksums are on `main` (`src/stsae/measure/behaviors/`, `extract.py:FROZEN_DATASET_SHA256`), and extraction refuses any file whose sha256 differs.
  The language-switch text is Wikipedia-derived and CC BY-SA; the repo carries no license or attribution file for it yet.
- The per-run cluster folders with raw probe scores; the two `gap` files above are their summaries.
