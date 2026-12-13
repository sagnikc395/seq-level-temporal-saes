# Stage CSV schemas (frozen)

Each stage writes its own CSVs under `results/stage{1,2,3}/`, and
`analysis/make_tables.py --stage {1,2,3}` is the only thing that turns them into
the paper's tables. The column sets below are **frozen** in the same sense as
`results/<run_id>/` (`README.md`, `CLAUDE.md`): three people write table and
figure code in parallel against them, so adding, renaming or dropping a column
is a change to a shared contract, not a local edit.

The columns are the ones every threshold in `PREREGISTRATION.md` §8 reads from —
that document is the source of the meanings below, and `tests/test_tables.py`
fails if this file, the code, and §8 disagree.

`analysis/make_tables.py:SCHEMA` is the machine-readable copy. A CSV with a
missing required column, an unknown extra column, a duplicate column, or a
non-numeric cell in a `num` column is **rejected with the column named** — a
typo in a header must not become a silently empty table cell.

Conventions, all six files:

- **One row is one measurement**, not one aggregate: `(behavior, layer, K)` for
  Stage 1, `(behavior, arm, K, alpha, seed)` for Stage 2 arms, one
  `(behavior, tau, seed)` for the Stage 2 regeneration profile, and one `run_id`
  for Stage 3. Stage 2 rows retain their seed; the pooled H2 arm-3-minus-arm-2
  contrast is repeated on arm 3 rows.
- **`num` columns parse as floats.** An empty cell is allowed and means *not
  applicable* (`n_candidates` outside the selected arm, `motif_frac_onset`
  outside `conv`); it prints as `--`. It never means zero.
- **`ci_lo`/`ci_hi` are the 95% bounds on that row's headline statistic** — `G`
  for `gap.csv`, `rho` for `epiplexity.csv`, per-seed `auc` for `arms.csv`,
  example-bootstrap `R_tau` for `regeneration.csv`, and `fve` for `core.csv`.
  `arms.csv:delta_ci_lo`/`delta_ci_hi` bound the pooled H2 contrast.
- **`git_sha` is required wherever a number could reach the paper.** The schema
  fixtures under `tests/fixtures/results/` carry `git_sha: example`, and
  `make_tables.py` warns on them the way it warns on a dummy run.
- **Position-bearing columns name one index.** `tau` is a lag inside a window
  ($0 \dots K-1$), never an absolute position; Stage 3's numbers are all over
  `G` ($s \in [14, 254]$, i.e. $p \in [15, 255]$). Original token positions `p`
  appear only in `data/behaviors/*.jsonl` (`span`, `t`), never in these CSVs.
  `PLAN.md` 3.3 ("The one position contract") is the table, and
  `src/stsae/positions.py` is the only code that converts between them (#41).
- **`results/` holds measured numbers only.** The example CSVs and the dummy
  runs that let table and figure code be written before a run finishes live under
  `tests/fixtures/results/`, in the same layout, so `make_tables.py --stage N
  --results tests/fixtures/results` exercises the schema on a fresh checkout.
  `--results results` on a stage with no run fails by naming the missing file,
  which is the honest answer. What is measured today: `stage1/gap.csv`,
  `stage1/epiplexity.csv`, `stage1/context_correction.csv`, and the 57 trained runs in `results/baseline_repro/`
  (`summary.md` is their table).

## Exported kernels (`results/stage3/kernels/<run_id>/`, #33)

Not a CSV, so `make_tables.py` does not read it. `python -m stsae.export --run
<run_id> --out results/stage3/kernels/<run_id>/` writes two files from
`results/<run_id>/`, and Stage 2's kernel arm reads them with
`stsae.export.load_kernels`:

- `kernels.safetensors`: one float32 tensor `kernels`, `[M, K, d]`. It is
  byte-equal to the run's `W_dec`; the permutation from the model's `[M, d, K]`
  parameter was applied when the run was saved (`ConvSAE.kernels()`).
- `meta.json`: `run_id`, `arm`, `model`, `model_revision`, `hidden_states_index`, `hidden_states_index_source`, `depth`, `K`, `M`,
  `k_bar` (traces per position), `effective_l0`, `scale_c`, `burn_in`,
  `threshold`, `causal`, `dec_offset`, `tap_lag`, `position`, `space`, `shape`,
  `dtype`, `git_sha`, `source_sha256`. Every field is filled from the run's own
  `metrics.json`, `config.yaml` and `dictionary.safetensors`, or the export
  raises naming the missing one.

Four facts a reader must not guess: **depth**, `hidden_states_index` is an index into the model's `hidden_states` (`hidden_states[i]` is the output of block `i - 1`), and Stage 1's "layer 8" is `hidden_states[9]`, so compare the index, not the word. It is the run's configured `data.layer`; `hidden_states_index_source` says whether the export also checked it against the activation cache's own `meta.json` (it raises on a disagreement, and says "not checked" when the cache is not reachable from the config's `data.root`); **lag**, `kernels[m, tau]` is written at SAE
index `s + tau - dec_offset` when atom `m` fires at `s`, with `dec_offset = 0`
for a causal run and `(K - 1) // 2` otherwise; **index**, the run dropped the attention sink, so `p = s + 1` (#41) and tap `tau` lands on
original position `s + 1 + tau - dec_offset`; the export raises for a run with `drop_sink` false; **space**, kernels are in scaled space `x = scale_c * h`,
so the vector to add to the residual stream is `kernel / scale_c`.

Every `[K, d]` slice must have Frobenius norm 1 within 1e-5. A slice that does
not is reported by raising; it is never renormalised. An export never
overwrites an earlier one, and a run with `git_sha` `unknown` or a dummy run is refused. Any run whose
`W_dec` is `[M, K, d]` exports, including a `K = 1` baseline. The consumer was
Stage 2's arm 7, which is cut (#24), so nothing reads these today.

## `results/stage1/gap.csv`

| Column | Type | Required | Meaning | Ticket |
|---|---|---|---|---|
| `behavior` | txt | yes | one of entities, structural, langswitch | #12 |
| `layer` | num | yes | 8 for the headline, 0 for the sanity probes | #12 |
| `K` | num | yes | probe window length | #12 |
| `G` | num | yes | control-adjusted gap, the H1 primary | #12 |
| `S` | num | yes | untied − tied window probe (ordered-ness) | #12 |
| `D_L8` | num | yes | layer-8 raw gap | #12 |
| `select_best_single` | num | yes | best single-position AUROC, for the ceiling/floor exclusions | #12 |
| `ci_lo` | num | yes | 2.5% bootstrap bound | #12 |
| `ci_hi` | num | yes | 97.5% bootstrap bound | #12 |
| `raw_p` | num | yes | uncorrected bootstrap p | #12 |
| `holm_p` | num | yes | Holm-corrected p within the confirmatory family | #12 |
| `n_bootstrap` | num | yes | bootstrap replicates, ≥ 10000 | #12 |
| `verdict` | txt | yes | supported / not supported / inconclusive / excluded | #12 |
| `git_sha` | txt | yes | provenance | #6 |
| `seed` | num | no | probe/bootstrap seed | #6 |
| `n_tests` | num | no | family size used for the Holm/BH correction | #6 |

## `results/stage1/epiplexity.csv`

| Column | Type | Required | Meaning | Ticket |
|---|---|---|---|---|
| `area_natural` | num | yes | area under the loss curve above final loss, natural order | #16 |
| `area_shuffled` | num | yes | the same, token order shuffled within the window | #16 |
| `delta_e` | num | yes | `area_natural − area_shuffled` | #16 |
| `rho` | num | yes | `delta_e / area_shuffled`, the go/no-go statistic | #16 |
| `ci_lo` | num | yes | 95% lower bound on `rho` over seed pairs | #16 |
| `ci_hi` | num | yes | 95% upper bound on `rho` | #16 |
| `seed` | num | yes | the seed shared by the pair | #16 |
| `decision` | txt | yes | go / no-go / borderline | #16 |
| `rho_post_warmup` | num | yes | S1 (secondary): `rho` with the areas started at the end of that run's lr warmup | #16 |
| `final_gap` | num | yes | S2 (descriptive): `1 - L_f,natural / L_f,shuffled`, per pair | #16 |
| `git_sha` | txt | no | provenance | #6 |

## `results/stage1/context_correction.csv`

One row per SAE run, variant and lag. `ci_lo`/`ci_hi` bound `error_removed`
over evaluation documents. A variant written `a - b` is the difference between
two variants with the same weight count.

| Column | Type | Required | Meaning | Ticket |
|---|---|---|---|---|
| `run_id` | txt | yes | the `results/<run_id>/` of the token-level SAE | #15 |
| `variant` | txt | yes | diagonal, pairs, their controls and differences | #15 |
| `lag` | num | yes | lag in tokens | #15 |
| `n_weights` | num | yes | fitted correction weights | #15 |
| `error_removed` | num | yes | `1 − SSE_ctx / SSE_base`, or a difference of two | #15 |
| `ci_lo` | num | yes | 2.5% bootstrap bound | #15 |
| `ci_hi` | num | yes | 97.5% bootstrap bound | #15 |
| `hs_index` | num | yes | `hidden_states` index the activations were read at | #15 |
| `git_sha` | txt | yes | provenance | #6 |

## `results/stage2/arms.csv`

| Column | Type | Required | Meaning | Ticket |
|---|---|---|---|---|
| `arm` | num | yes | 1–8, as numbered in `PLAN.md` 3.2 | #21 |
| `behavior` | txt | yes | behavior the arm was graded on | #21 |
| `K` | num | yes | injection window length | #21 |
| `alpha` | num | yes | total injection norm; blank for prompting arm 8, which has no α | #21, #50 |
| `success` | num | yes | judge concept-success score; arm 8 is its α-independent reference | #21, #50 |
| `fluency` | num | yes | judge fluency score at this α; arm 8 is α-independent | #21, #50 |
| `auc` | num | yes | area under this arm's success–coherence curve; blank for arm 8 | #21, #50 |
| `ci_lo` | num | yes | 95% lower bound on `auc` | #21 |
| `ci_hi` | num | yes | 95% upper bound on `auc` | #21 |
| `auc_delta` | num | yes | paired seed × prompt mean `AUC(arm 3) - AUC(arm 2)`, populated on arm 3 rows | #21 |
| `delta_ci_lo` | num | yes | paired seed × prompt bootstrap 95% lower bound on `auc_delta` | #21 |
| `delta_ci_hi` | num | yes | paired seed × prompt bootstrap 95% upper bound on `auc_delta` | #21 |
| `n_bootstrap` | num | yes | bootstrap replicates | #21 |
| `n_tests` | num | yes | family size used for the BH correction | #21 |
| `n_candidates` | num | yes | candidates a selected arm chose from; arm 7 is cut (#24), so always blank | #24 |
| `judge_id` | txt | yes | judge model and revision | #20 |
| `seed` | num | yes | judge/generation seed | #21 |
| `git_sha` | txt | yes | provenance | #6 |

## `results/stage2/regeneration.csv`

| Column | Type | Required | Meaning | Ticket |
|---|---|---|---|---|
| `tau` | num | yes | lag from the injection site | #22 |
| `R_tau` | num | yes | `cos(x_steer − x_clean, w_tau)` | #22 |
| `ci_lo` | num | yes | 95% lower bound on `R_tau` | #22 |
| `ci_hi` | num | yes | 95% upper bound on `R_tau` | #22 |
| `null_lo` | num | yes | shuffled-direction null, lower edge | #22 |
| `null_hi` | num | yes | shuffled-direction null, upper edge | #22 |
| `mean_later_R` | num | yes | mean `R_tau` over tau >= 1, repeated on each row | #22 |
| `mean_later_ci_lo` | num | yes | held-out-example bootstrap 95% lower bound on `mean_later_R` | #22 |
| `mean_later_ci_hi` | num | yes | held-out-example bootstrap 95% upper bound on `mean_later_R` | #22 |
| `mean_later_null_lo` | num | yes | bootstrap 2.5% bound for the direction-shuffle-seed × example mean | #22 |
| `mean_later_null_hi` | num | yes | bootstrap 97.5% bound for the direction-shuffle-seed × example mean | #22 |
| `behavior` | txt | yes | behavior | #22 |
| `seed` | num | yes | direction-shuffle seed; observed H3 values are deterministic across seeds | #22 |
| `n_bootstrap` | num | yes | bootstrap draws used for the intervals; at least 10,000 for a Stage 2 run | #22 |
| `git_sha` | txt | no | provenance | #6 |

## `results/stage3/core.csv`

Written by `python -m stsae.evaluate --results <root> --acts <cache>`
(`src/stsae/eval/core_csv.py`, #31), after it has refreshed every run's
`metrics.json`, from the frozen `results/<run_id>/` schema and nothing else. One
row per `(run_id, seed)`. Four rules the writer enforces, because they are the
difference between a comparison and a number:

- A run is **skipped loudly** (named on stdout, no row) when it is a dummy or
  has `git_sha` `unknown`, when `dictionary.safetensors` has no `threshold`
  (inference would not be the causal path, #28), when a required metric is
  missing, or when `loss_recovered` is present without its two baselines
  `ce_clean` and `ce_zero` in `metrics.json`. Loss recovered is a ratio against
  those baselines; without them it cannot be told apart from a value
  approximated off FVE.
- `ci_lo` / `ci_hi` are the 95% Student-t interval of `fve` over the seeds of
  one `(arm, K, M, k)` family, `n - 1` degrees of freedom. A single-seed family
  leaves both cells empty.
- `n_tests` is the size of the Stage 3 secondary family (K × arm,
  `PREREGISTRATION.md` §7.3), counted over on-budget rows. It is empty on the
  pre-registered primary configuration's rows (`conv`, K = 4) and on off-budget
  rows, which are descriptive.
- Nothing measured under the root means the writer **raises** rather than
  writing an empty table.

`analysis/make_tables.py --stage 3` emits `stage3_core.tex` (every column,
verbatim) and `stage3_contrast.tex`: Conv-SAE − BatchTopK (K = 1) paired within
seed, with the 95% interval over seeds and whether it excludes 0 — the H4
secondary criterion in `PREREGISTRATION.md` §5. Only rows inside the write
budget (20 ± 10%) enter that contrast, so the off-budget `pareto` block cannot
reach it, and several runs of one configuration at one seed are averaged within
that seed before pairing.

A second model (#34) gets its **own results root** (`$STSAE_RESULTS_GEMMA`), so
its rows land in their own `stage3/core.csv`: this schema has no model column,
and a mixed root would pair a Gemma run against a Pythia one. The model is
recorded in `run_id` through `tag: gemma` in `configs/gemma.yaml`.

| Column | Type | Required | Meaning | Ticket |
|---|---|---|---|---|
| `run_id` | txt | yes | the `results/<run_id>/` this row came from | #31 |
| `arm` | txt | yes | batchtopk / tsae / conv | #31 |
| `kernel_width` | num | yes | K | #31 |
| `n_atoms` | num | yes | dictionary size M | #31 |
| `k` | num | yes | per-position sparsity target | #31 |
| `seed` | num | yes | training seed | #31 |
| `fve` | num | yes | fraction of variance explained on G | #31 |
| `loss_recovered` | num | yes | cross-entropy loss recovered | #31 |
| `frac_alive` | num | yes | fraction of live features | #31 |
| `trace_l0` | num | yes | active traces per position | #31 |
| `effective_l0` | num | yes | (m, τ) pairs writing to an output position | #31 |
| `measured_writes_mean` | num | yes | measured mean of `n_s` over G; must be 20 ± 10% | #27 |
| `motif_frac_onset` | num | yes | fraction of kernels classified `onset` | #32 |
| `ci_lo` | num | yes | 95% lower bound over seeds | #31 |
| `ci_hi` | num | yes | 95% upper bound over seeds | #31 |
| `n_tests` | num | yes | family size used for the BH correction over the Stage 3 secondary family (K x arm); empty on the primary row | #44 |
| `git_sha` | txt | yes | provenance | #31 |

## Stage 3 temporal-use diagnostics

`python -m stsae.evaluate --temporal-use` writes the diagnostic CSV
`results/stage3/temporal_use.csv`. Each row describes one dictionary or
checkpoint.

| Column | Meaning |
|---|---|
| `run_id` | The `results/<run_id>/` directory |
| `step` | Checkpoint step or final step from `metrics.json`. Blank if unknown |
| `motif_frac_onset` | Fraction of kernels classified as onset |
| `effective_duration_mean` | Mean of exp(entropy) over the normalized lag-norm profiles |
| `participation_ratio_mean` | Mean participation ratio of squared singular values |
| `across_lag_cosine_median` | Median signed cosine over all distinct nonzero slice pairs within an atom, pooled over atoms. Blank if there are no such pairs |

## Stage 3 pilot dictionaries

`results/stage3/pilot_dictionaries.csv` is exploratory: one row per trained
dictionary that was rescored on held-out text (2026-12-13). It is not the frozen
`core.csv` of #31 and no table generator reads it. Run settings come from each
run's saved `config.yaml`; the training code's git sha was not recorded. Rules and
caveats: `docs/side_experiments/2026-12-13/`.

| Column | Meaning |
|---|---|
| `run_id` | Run directory on COOK |
| `model` | `standard` or `deduped` Pythia-160M |
| `arm`, `kernel_width`, `n_atoms`, `k` | Architecture and per-position code budget |
| `causal`, `shuffled_tokens` | Causal encoder; trained on tokens shuffled within the window |
| `seed`, `total_tokens`, `dead_after_tokens`, `lr` | Training settings |
| `fve_heldout` | Fraction of variance explained on 128 pile-10k documents, pooled |
| `fve_train_windows` | The stored value, on training-cache windows |
| `ce_recovered_heldout` | Cross-entropy recovered on the same 128 documents (invalid for non-causal runs) |
| `frac_alive`, `measured_writes` | Stored live fraction and mean entries written per position |
| `reproduced` | The independent rescore matched the stored FVE, L0, writes and live fraction |

