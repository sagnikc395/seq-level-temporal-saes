# Beyond Single-Position Interventions

Measuring, steering, and discovering **multi-position** representations in
language models.

**Deepesh Parpani · Harish Srinivasan · Sagnik Chatterjee**, CS690S final project.

| Artifact | Path |
|---|---|
| Design document (architecture, accounting, position contract) | [`PLAN.md`](PLAN.md) |
| Measured numbers | [`results/`](results) |
| Evidence, rules fixed before each run, raw outputs | [`docs/`](docs) |
| Per-PR history with authors | [`CHANGELOG.md`](CHANGELOG.md) |

The written deliverables — the final report, the talk and the submitted
proposal — were handed in and are no longer kept in this repository; `report/`,
`slides/` and `proposal/` were removed after submission. This README and
[`docs/`](docs) are now the self-contained record: every number in §2 and §3 is
here with the artifact it was read from. `analysis/workshop_numbers.py` still
regenerates the report's Stage 1 value macros from those artifacts (§5.6).


## 1. The question

Most activation interventions read or write the model at one token position.
Many behaviors play out over several. We asked the same question three ways on
layer 8 of Pythia-160M, with a window of `K = 4` positions:

1. Measure: does a reader that sees four successive hidden states decode a
   property better than the best reader that sees one? (`src/stsae/measure/`)
2. Steer: does a *different* direction per position beat the *same* direction
   repeated, at matched injection norm? (`src/stsae/steer/`)
3. Discover: does a causal 1D convolutional SAE, whose atoms are K-step motifs,
   find that structure without labels, at the same number of writes per token as
   a token-local BatchTopK SAE? (`src/stsae/models/`, `src/stsae/train/`,
   `src/stsae/eval/`)

Each hypothesis had a numeric bar fixed before the run. Sections 2 and 3 print
every bar next to the result it was meant to judge.

## 2. Headline: what we found

| | Hypothesis | Pre-registered bar | Measured |
|---|---|---|---|
| **H1** | A four-position reader beats the best single position (control-adjusted gap `G`) | `G ≥ 0.03` AUROC, Holm-corrected `p < 0.05` | `G = +0.029` [+0.015, +0.042] standard, `+0.018` [+0.004, +0.032] deduped (open-delimiter task) |
| **H2** | Position-specific directions steer better than one direction repeated | `ΔAUC ≥ 0.05`, paired 95% CI excludes 0 | success AUC ≈ 0.03 for both arms, `ΔAUC ≈ −0.00003` |
| **H3** | Injecting only the first slice regenerates the later-position directions | mean `R_τ (τ≥1) ≥ 0.20`, CI above the shuffled null | `0.030` [0.028, 0.033] vs null [0.028, 0.031]; sanity check `R₀ = 0.216` (expected ≈ 1) |
| **H4** | Unlabelled Conv-SAE kernels reach half the supervised steering AUC | ratio `≥ 0.50`, CI excludes 0.50 | not run. The arm it compared against (a learned-kernel steering arm) was cut, and Stage 3 was evaluated on reconstruction and controls instead |

Our strongest positive signal was not one we registered. A reader that *shares*
one weight vector across the four positions beats both the separate-weight
reader and the best single position, and it repeats on fresh documents (§3.1).
The smaller reader may simply be easier to fit, so we report this as
exploratory.

On the discovery side the answer is clean and negative. At a matched write
budget the token-local baseline reconstructs better at every training budget we
ran (0.875 vs 0.778 held-out FVE at 500M tokens), and a positive control with
planted motifs recovered only 2-4 of 10, so we cannot tell a missing-structure
story apart from a training-failure story (§3.3).

## 3. Results, with the evidence behind them

### 3.1 Stage 1: measurement (`src/stsae/measure/`, `results/stage1/`)

Every reader is an L2 logistic regression on layer-8 residual states
(`hidden_states[9]`, the output of block 8), float32. *Single* sees one position
at offset `τ ∈ {0,1,2,3}`; `τ*` is the best offset on the select split.
*Separate* has one weight vector per position; *shared* averages the four
positions and applies one vector; *control* sees the `τ*` position plus three
positions from an unrelated document, so it always has more inputs than the
single reader. The registered statistic is

```
G = AUROC(separate) − max{ AUROC(single), AUROC(control) }
```

Splits are by source document (50/25/25 fit/select/test); regularisation is
chosen by grouped 5-fold CV on the fit split.

Five behavior datasets, built by `src/stsae/measure/behaviors/`:

| Behavior | n (test) | Best single | `G` [95%] | shared − separate [95%] | Role |
|---|---|---|---|---|---|
| Structural (open delimiter) | 1000 | 0.779 | **+0.029** [+0.015, +0.042] | +0.016 [+0.008, +0.024] | the only eligible H1 test |
| Multi-token entities | 898 | 0.975 | n/a | −0.020 [−0.031, −0.011] | excluded: one position already exceeds the 0.97 ceiling |
| Language switch | 1000 | 0.949 | n/a | −0.039 [−0.051, −0.027] | descriptive |
| AxBench concept | 722 | 0.723 | −0.058 [−0.111, −0.001] | +0.041 [+0.018, +0.063] | negative control (no token-order structure expected) |

The structural task is a minimal-pair design: both members contain an earlier
opener, the closed member has its closer at position `c`, and the readout comes
8 to 38 tokens after `c`, so the edit falls outside every four-token window and
the four token IDs inside the window are identical within a pair. A reader of
token IDs alone scores exactly 0.5, and we check it.

Replication on fresh documents (deduped model, 1000 records from 500 new
documents):

| Reader / contrast | Original (deduped) | Fresh (deduped) |
|---|---|---|
| Single, at `τ*` | 0.779 | 0.765 |
| Separate weights | 0.797 | 0.807 |
| Shared weights | 0.813 | 0.825 |
| shared − separate | +0.016 [+0.008, +0.024] | **+0.018** [+0.008, +0.027] |
| shared − single | +0.034 | +0.060 [+0.045, +0.074] |
| separate − single | +0.018 | +0.042 [+0.028, +0.056] |

Caveats. The selected single offset was again at the edge of the window, so an
*earlier* single position could still match the window reader. The AxBench
control also shows a positive shared − separate contrast, which weakens it as a
yardstick. And a planted-signal calibration (`docs/stage1_evidence/issue-99/`)
missed its no-gain target, so we cannot read the form or size of the structural
signal off it.

Token-order go/no-go (epiplexity, `results/stage1/epiplexity.csv`). We trained
Conv-SAEs (K = 8, 50M tokens) on natural and within-window-shuffled token order
in 5 seed pairs and compared areas under the loss curves,
`ρ = (A_nat − A_shuf)/A_shuf`. The rule was: proceed if mean `ρ ≥ 0.10` and the
95% interval excludes 0. Measured `ρ = 0.129` [0.091, 0.167], so we spent the
Stage 3 compute. A later null calibration on structureless data gave `0.088`
against a required `|ρ| < 0.02`; the compute decision followed the rule, but the
number is no evidence of temporal structure.

Reconstruction from past codes (`results/stage1/context_correction.csv`).
Replicating the context correction of Persistent SAEs on our own 500M-token
BatchTopK dictionaries: at lag 1, the same-feature correction minus its shuffled-past
control removes 0.916% of the SAE's error on the standard model and 0.819% on
the deduped one, against 0.89% published. Ordered feature *pairs*, selected by
lag lift, remove less than the same number of strongest same-feature weights and
more than random pairs, at every lag and on both models. Descriptive: one SAE
per model, one linear fit per lag.

### 3.2 Stage 2: steering (`src/stsae/steer/`)

At Pythia-160M layer 8, from the fit split we estimate the single-position
direction `v = E[x_T | y=1] − E[x_T | y=0]` and the position-specific `w_τ` for
`τ ∈ {0..3}`. The arms are norm-matched to one total Frobenius budget `α` at the
registry boundary (`steer/arms.py`), so a win cannot come from injecting harder.
Arm 2 repeats `v` over the window, arm 3 applies `w_τ` per position, arms 4 and
5 are first-slice-only and later-slices-only controls, arm 8 is a prompt-only
reference. A fixed local Qwen2.5-3B-Instruct judge scores success and fluency;
the statistic is the normalised area under the success curve over a shared `α`
sweep that includes `α = 0`.

The scored run used multi-token entities (the registered fallback, chosen by
per-position direction divergence on the select split, before generation).
`α ∈ {0, 5.8, 11.6, 17.3}`; 880 prompts × 3 seeds = 2,640 completions per
condition, 55,440 completions in total, 39,600 of them at nonzero strength.
Completions and the judge cache ship in the `stage2-entities` release.

For H2, success AUC was ≈ 0.03 for both arm 2 and arm 3, so
`ΔAUC ≈ −0.00003`, far below the 0.05 bar. Steering does visibly change the text
at `α = 17.3` — the completions in the `stage2-entities` release show it — but
success was low
across the whole sweep, so this is a weak test and does not refute
position-specific steering.

For H3, with only `w₀` injected at `α = 11.6`, mean alignment over later lags
was 0.030 [0.028, 0.033] against a shuffled-direction null of [0.028, 0.031].
The injection-position check gave `R₀ = 0.216` where ≈ 1 was expected: we
compared changes in the *final* hidden state against directions estimated at
layer 8, and the intervening blocks plus final layer norm can rotate that
difference. The fix is teacher-forced passes read at the
injection layer; we did not run it.

### 3.3 Stage 3: discovery (`src/stsae/models/`, `results/baseline_repro/`, `results/stage3/`)

There are 57 run directories under
[`results/baseline_repro/runs/`](results/baseline_repro/runs), each with its
frozen `config.yaml` + `metrics.json`: BatchTopK, our T-SAE reimplementation,
and Conv-SAE at K = 4, on standard and deduplicated Pythia-160M, at 50M / 150M /
500M tokens, seeds 0 to 2, plus nine single-seed diagnostics.
[`results/baseline_repro/summary.md`](results/baseline_repro/summary.md) is the
table; `docs/baselines/README.md` lists all twelve deviations from the published
recipe before any number, because they decide how to read it.

| Arm | Model | Tokens | FVE (mean of 3 seeds) | CE recovered | trace L0 | effective L0 |
|---|---|---|---|---|---|---|
| batchtopk | pythia-160m | 500M | 0.8854 | 0.955 | 19.88 | 19.88 |
| tsae | pythia-160m | 500M | 0.8851 | 0.955 | 19.92 | 19.92 |
| conv (K=4) | pythia-160m | 500M | 0.7980 | 0.872 | 4.99 | 19.83 |
| batchtopk | deduped | 500M | 0.8947 | 0.954 | 20.00 | 20.00 |
| conv (K=4) | deduped | 500M | 0.8174 | 0.877 | 5.02 | 19.97 |

Reference points: 0.94 ± 0.01 (Persistent SAEs) and 0.95 (T-SAE paper) for
BatchTopK. We land below both, and `docs/baselines/README.md` attributes most of
it to scoring on the burn-in-trimmed region `G`.

At a matched budget, to write ≈ 20 entries per token, Conv-SAE picks 5
codes per position from 4,096 four-position kernels; BatchTopK picks 20 codes
from 16,384 single-position atoms. Rescored on 128 held-out Pile-10k documents
at 500M tokens, Conv-SAE gets 0.778 and BatchTopK 0.875, mean of three seeds.
BatchTopK is ahead at every training budget and every matched write budget we
tried.

Exploratory follow-ups (`docs/side_experiments/`, 2026-12-12 and 12-13; one
`RULE.md` fixed before reading each score, one `RESULT.md` after, hashes in
`RUNLOG.md`; rescored dictionaries in
[`results/stage3/pilot_dictionaries.csv`](results/stage3/pilot_dictionaries.csv)):

- Width costs variance explained. At 20 codes per token and equal parameters,
  FVE falls 0.852 → 0.841 → 0.801 → 0.732 for K = 1, 2, 4, 8.
- It is not just a smaller dictionary. A Conv-SAE with 4× the parameters reaches
  0.822 against the baseline's 0.852; a 4,096-atom BatchTopK scores 0.68 where
  Conv scores 0.756.
- It is not dead features either. With faster revival, 97% of Conv features were
  live at 500M tokens and it was still 0.078 behind.
- The kernels barely use their width. Median effective width of frequently
  active kernels is 1.36 of 4 slots, and zeroing their contribution to the next
  three positions costs 0.733 → 0.609 FVE.
- Order does matter for reconstruction: 0.800 natural vs 0.733 when trained on
  within-window-shuffled tokens (one seed).
- No probe advantage. On open-delimiter state from 20 sparse features, Conv
  scores 0.630 against four-token BatchTopK's 0.663 and T-SAE's 0.670; on
  passage source, Conv led on 2 of 5 corpora where the rule needed 3.
- The positive control failed. On synthetic activations with ten planted
  four-step motifs, the causal model recovered 2 to 4 per seed (2 to 7
  non-causal), and most unmatched kernels were time-shifted copies of a planted
  motif. That failure is the limit on every negative above.
- Kernels do steer, beating random kernels and their own slices reordered at
  matched fluency cost on three dictionaries. They did not beat their own mean
  direction repeated, which is the comparison that would have mattered.

### 3.4 What is deliberately absent

- The learned-kernel steering arm (Conv kernels injected as a Stage 2 arm) was
  cut, so H4 has no confirmatory number. `src/stsae/export.py` still exports
  kernels in the documented format; nothing consumes them.
- `results/stage2/arms.csv` and `regeneration.csv` are not committed. The Stage 2
  numbers in §3.2 come from the scored run whose completions and judge cache are
  in the `stage2-entities` release.
- `results/stage3/core.csv` is not committed either; the Stage 3 numbers come
  from `results/baseline_repro/` (frozen per-run metrics) and the rescoring CSV.
  `src/stsae/eval/core_csv.py` writes `core.csv` from full run directories, which
  live on the COOK cluster.
- A Gemma-2-2B second-model config, its dimension assertion and its Unity job
  exist (`configs/gemma.yaml`, `scripts/slurm/40_gemma.sbatch`) and were never
  run.

## 4. Repository map

| Path | What is in it |
|---|---|
| `src/stsae/measure/` | Stage 1: behavior builders, activation extraction, probes, the gap statistic and its controls, epiplexity, context correction, lag lift |
| `src/stsae/steer/` | Stage 2: directions, the norm-matched arm registry, injection, generation, the pinned judge, the α sweep, the H3 regeneration profile, `run_stage2` end to end |
| `src/stsae/models/` | `sae.py` (BatchTopK), `tsae.py` (T-SAE reimplementation), `conv_sae.py` (the contribution), `sparsity.py` |
| `src/stsae/train/` | `config.py` (accounting resolution), `loop.py` (training, resume, checkpointing) |
| `src/stsae/eval/` | FVE / L0 / CE-recovered core eval, the K=1 identity check, kernel taxonomy, temporal-use diagnostics, `core.csv` writer |
| `src/stsae/data/` | contiguous windows, cached activation shards with provenance, behavior-record schema |
| `src/stsae/cache_acts.py`, `evaluate.py`, `export.py` | CLI entry points |
| `configs/` | `base.yaml` (all accounting sentinels), `grid.yaml` (append-only grid), `gemma.yaml`, `stage1/FREEZE.*.yaml` |
| `scripts/slurm/` | the Unity chain: cache → check → smoke → grid → eval → tables → sync |
| `scripts/stage1_cook/`, `scripts/baselines_cook/` | the COOK launchers that actually produced the Stage 1 and Stage 3 numbers |
| `analysis/` | `make_tables.py` (stage CSV → LaTeX, schema-enforcing), `workshop_numbers.py` (every Stage 1 value macro), `figures/` |
| `tests/` | 57 test files, including the three standing gates |
| `docs/` | per-experiment evidence: the rule fixed beforehand, the code, the raw output, the verdict |
| `results/` | measured numbers only (example CSVs live in `tests/fixtures/results/`) |

## 5. Reproducing it

### 5.1 Laptop, no GPU, no cluster account

```bash
uv sync --extra dev
uv run python scripts/make_fixture.py --synthetic   # tests/fixtures/tiny_acts.npz
uv run pytest tests -q                              # scope to tests/: docs/ holds side-experiment scripts
```

Everything develops against `tests/fixtures/tiny_acts.npz` and the committed
`tests/fixtures/results/dummy-*/` runs, so the table and figure code runs on a
fresh checkout with no training run:

```bash
uv run python analysis/make_tables.py --stage 1 --results results --out /tmp/tables
uv run python analysis/make_tables.py --stage 3 --results tests/fixtures/results --out /tmp/tables
```

### 5.2 Data and artifacts (GitHub releases)

`data/behaviors/*.jsonl` is gitignored, and the Pile revision those files were
drawn from was not pinned, so rebuilding them does not reproduce the pinned
hashes. Use the releases as they are:

| Release | Contents |
|---|---|
| [`stage1-frozen-datasets`](../../releases/tag/stage1-frozen-datasets) | the five frozen behavior datasets + `SHA256SUMS`; unzip at the repo root into `data/behaviors/` |
| [`stage2-entities`](../../releases/tag/stage2-entities) | the Stage 2 run: `data.tar.gz`, `results.tar.gz` (55,440 completions + judge cache), `runs.tar.gz` (activations) |

`results/stage1_frozen_datasets.zip` and `results/stage2.tar.gz` are the same
artifacts kept in-tree. Extraction refuses any behavior file whose sha256
differs from `src/stsae/measure/extract.py:FROZEN_DATASET_SHA256`.

### 5.3 Stage 1

One behavior at a time: extract its activations at the hooks the analysis
needs, fit the readers (`--mode dryrun` on fit/select, then `--mode final`,
which reads the test split exactly once and drops a `TEST_READ` marker so it
cannot be read twice), then run the gap, the control reader and the BH reader
over the finished runs.

```bash
uv run python -m stsae.measure.extract --behavior structural --hooks 0,4,9,11 \
  --run-id s1-structural-F --out-dir runs/acts --model-revision "$PYTHIA_REVISION"

uv run python -m stsae.measure.run_behavior --behavior structural --mode final \
  --acts-dir runs/acts/s1-structural-F/structural --run-id s1-structural-F \
  --freeze-file configs/stage1/FREEZE.yaml --runs-dir runs

uv run python -m stsae.measure.gap --out-run-id s1-gap-F --runs-dir runs \
  --structural s1-structural-F --entities s1-entities-F --langswitch s1-langswitch-F \
  --B 10000 --seed 20261111
uv run python -m stsae.measure.control_report --run-id s1-persistence-F \
  --out-run-id s1-control-F --gap-run-id s1-gap-F --freeze configs/stage1/FREEZE.yaml
uv run python -m stsae.measure.bh_report --freeze-id F --out-run-id s1-bh-F \
  --gap-run-id s1-gap-F --freeze configs/stage1/FREEZE.yaml

# saved analysis -> the committed CSV. These archived outputs are the ones the
# committed results/stage1/gap.csv was written from, so this reproduces it:
uv run python -m stsae.measure.gap_csv \
  --json docs/stage1_evidence/raw/gap_A_v1_20261109.json --git-sha f5f67f1 \
  --bh docs/stage1_evidence/raw/bh_A_v1_20261109.json \
  --layers docs/stage1_evidence/raw/gap_layers_A_20261126.json --layers-git-sha 286829e \
  --out results/stage1/gap.csv
uv run python -m stsae.measure.context_correction --run <run_id> \
  --acts <pile10k_hs9.pt> --hs-index 9 --scale <c> --out results/stage1/context_correction.csv
uv run python analysis/workshop_numbers.py --out /tmp/stage1_numbers.tex
```

`scripts/stage1_cook/` holds the exact sbatch wrappers that produced the
committed numbers, including the rehearsal job that must pass before a final
run and the `preflight_git` check that refuses a dirty tree;
`configs/stage1/FREEZE.*.yaml` pins each analysis.

### 5.4 Stage 2

```bash
uv sync --extra cluster --extra judge --extra dev
uv run python -m stsae.measure.extract --behavior entities --hooks 9 \
  --run-id stage2-entities --out-dir runs/acts --model-revision "$PYTHIA_REVISION"

uv run python -m stsae.steer.run_stage2 \
  --records data/behaviors/multitoken_entity_v2.jsonl \
  --activations runs/acts/stage2-entities/entities/hs9.npy \
  --revision "$PYTHIA_REVISION" --layer 8 \
  --alphas 0 5.8 11.6 17.3 --h3-alpha 11.6
```

The runner verifies the activation manifest and the dataset checksum, refuses
synthetic records, requires a 40-character model commit sha, enforces one
shared α grid across arms (including `α = 0`), runs generation and H3 before
scoring, and resumes from saved completions by default. Judge staging is in
`docs/stage2_judge.md`; `docs/stage2_modal.md` and
`notebooks/stage2_judge.ipynb` are the two ways we actually scored it off the
cluster. `uv run python -m stsae.steer.score_stage2` scores saved completions
without regenerating them.

### 5.5 Stage 3

Direct entry points (every sbatch file is a thin wrapper over these):

```bash
python -m stsae.cache_acts --out "$STSAE_ACTS" --n-tasks 8 --task-id 0
python -m stsae.train --config configs/base.yaml [--grid configs/grid.yaml --index N] \
  --results "$STSAE_RESULTS" --set data.root=... train.max_steps=100
python -m stsae.evaluate --results "$STSAE_RESULTS" --acts "$STSAE_ACTS"
python -m stsae.evaluate --temporal-use --results results      # kernel-width diagnostics
python -m stsae.evaluate --first-checkpoint --results results --runs RUN_ID
```

On Unity, from a **login node** (set `STSAE_PI`, or `STSAE_ROOT` for a different
writable shared path, and submit `scripts/slurm/uv_sync.sbatch` once first):

```bash
bash scripts/slurm/pipeline.sh --dry-run    # the whole chain at 100 steps
bash scripts/slurm/pipeline.sh              # cache -> check -> smoke -> grid -> eval -> tables -> sync
bash scripts/slurm/train_grid.sh --dry-run  # ALWAYS first: 2 rows, 100 steps, no wandb
bash scripts/slurm/train_grid.sh headline   # one block of the grid
python scripts/slurm/gridinfo.py --results "$STSAE_ROOT/results"   # every row + state + progress
```

Each stage waits on the one before it with `afterok`, and the smoke job exits
non-zero when FVE ≤ 0.5, so a bad cache stops the chain instead of costing
~90 A100-hours. `train_grid.sh` selectors are block names from
`configs/grid.yaml` (`baselines`, `headline`, `pareto`), bare indices or
`lo-hi` ranges; `FORCE=1`, `PRINT_ONLY=1`, `CHAIN_EVAL=1`, `DEPEND=<jobid>`,
`STSAE_PARTITION`, `STSAE_THROTTLE`, `STSAE_MEM`/`STSAE_TIME` and
`STSAE_CONSTRAINT` change what it submits.

Two practical rules. Run `mkdir -p` on a job's log directory before submitting
it by hand, because slurm needs the `-o` directory to exist at submission or 36
array tasks land as `slurm-<jobid>.out` in the repo root. And sync wandb from a
login node (`scripts/sync_wandb.sh`), because compute nodes have no outbound
internet.

The committed Stage 3 numbers were produced on COOK, not Unity, with
`scripts/baselines_cook/` and three source patches recorded in
`docs/baselines/cook_baseline.patch` (applied to a copy, never to `src/`).
`docs/baselines/COOK_ARTIFACTS.md` maps every run to its cache and checkpoint.

### 5.6 Rebuilding the figures and the Stage 1 numbers

```bash
uv run python analysis/workshop_numbers.py --out /tmp/stage1_numbers.tex
uv run python analysis/figures/presentation_results.py    # -> analysis/figures/assets/*.pdf
uv run python analysis/make_tables.py --stage 1 --results results --out /tmp/tables
```

No value in the report's Stage 1 section was typed by hand: each one is a
`\val{...}` macro generated from the saved artifacts under
`docs/stage1_evidence/` and `results/stage1/`. The LaTeX sources are no longer
in the repository, so `make -C report` and the macro cross-check in
`tests/test_workshop_numbers.py` have nothing to run against — the generator
itself still runs, and reproduces the same macros from the same artifacts.

## 6. Conventions that make the numbers comparable

These decisions explain most of the code, and a reviewer who skips them will
misread the tables.

### Shuffling happens per window

Convolution needs contiguous sequences, so shuffling happens at the window level
everywhere. The one exception is the deliberate `shuffle_tokens` flag, which
shuffles *within* a window and exists only for the epiplexity and token-order
comparisons. `build_loader(cfg)` dispatches on `cfg.data.kind`: `cached`
(cluster) | `onthefly` (fallback) | `tensor` (laptop, over the fixture).

### Positions are `x_s = c·h_{s+1}` and all metrics live on `G`

Position 0 is the attention sink and is dropped, so SAE index `s` is original
position `p = s+1` and `N = 255`. Every model at every `K ≤ K_max`, K = 1
included, trains and evaluates on

```
G = { s : 14 ≤ s ≤ 254 }        (B = 2·K_max − 2 = 14, |G| = 241)
```

Burn-in positions still pass through the encoder and compete in sparsity
selection; they are out of the loss and out of every metric. `c` is a constant
per activation cache, measured at cache time over the surviving positions so
that `E‖x‖₂ = √d`, recorded in `metrics.json` with `drop_sink`, and checked
against the loader's first batch. Convert between `s` and `p` with
`src/stsae/positions.py`, never by hand.

### Three sparsity numbers, each measured and reported

`trace_l0` = active traces per position (≈ k); `effective_l0` = `(m, τ)` pairs
writing to an output position (≈ k·K); and the measured mean write count `n_s`
over `G`, which must land within ±10% of the baseline's 20 or the run aborts.
Arms are matched on *effective* L0, so a Conv-SAE at K = 4 with 5 codes per
position writes the same 20 entries per token as BatchTopK with 20 codes. Never
substitute one of the three for another.

### Accounting lives in config resolution

`train/config.py:resolve_derived` turns the sentinels in `configs/base.yaml`
into numbers so a grid row only names `K`: `n_atoms: param_matched → 16384 // K`,
`feature_matched → 16384`, `k: matched → 20 / K` (left fractional when K does
not divide 20, since BatchTopK pools over the batch and rounding would cost
K = 8 a fifth of its write budget).

Three arms share one `SAEOutput` and one `[B, M, L]` activation convention
(`models/__init__.py:ARMS → build_model`): `batchtopk`, `tsae`, `conv`. In
`ConvSAE`, encoder padding is left-only (`pad_left = K−1`) and the decoder crop
offset is 0, because a motif is written *forward* from its firing position.
Training-time BatchTopK selects across a whole batch and is therefore not
causal; inference uses one global threshold `θ` and is.

### Frozen schemas

`results/<run_id>/` is fixed (`config.yaml`, flat `metrics.json`,
`dictionary.safetensors` with `W_enc [M,d,K]` / `W_dec [M,K,d]` / `threshold`,
and `ckpt/step_*.pt` holding the first checkpoint and the latest two). Stage CSVs
under `results/stage{1,2,3}/` are frozen by column in
[`results/SCHEMA.md`](results/SCHEMA.md) and enforced by
`analysis/make_tables.py:SCHEMA` and `tests/test_tables.py`: a missing, extra or
duplicate column is rejected by name, so a header typo cannot become a silently
empty table cell. `results/` holds measured numbers only; the example CSV for
each path lives under `tests/fixtures/results/` in the same layout and carries
`git_sha: example`.

### Provenance pins

A cache records the dataset repo, config, revision and split plus the model repo
and revision, both resolved to commit shas at cache time and never a branch
name. "The Pile" is no longer one artifact and HF revisions move, so FVE and
`Δ_K` are incomparable across a silent change of either. `manifest.json` carries
the pins, every run's `metrics.json` copies them, `--verify` refuses a cache that
names a moving revision, and `data.pin.*` refuses a mismatched cache at load, by
field and value. Our runs pin `EleutherAI/pythia-160m @ 50f5173d…` and
`monology/pile-uncopyrighted @ 3be90335…`.

### One naming trap: layer 8 is `hidden_states[9]`

Stage 1's "layer 8" is `hidden_states[9]`, the output of block 8, while
`configs/base.yaml` defaults `data.layer: 8`. Compare the index, not the word: a
default Unity cache is not matched to the Stage 1 and baseline runs, which all
use hook 9.

### Controls

Dropping a baseline, a matched control probe or a norm match is the one
simplification this project does not accept, because those are what make a
number falsifiable. Drop a behavior, a layer or a seed instead.

## 7. Gates and tests

```bash
uv run pytest tests -q                         # 654 pass, 19 skip, ~12 min on a laptop
uv run pytest tests/test_causality.py          # gate 1
uv run pytest tests/test_k1_identity.py        # gate 2
sbatch scripts/slurm/90_smoke.sbatch           # gate 3: FVE > 0.5 on 1M tokens
```

Two known red spots on a bare checkout, neither of them a gate:
`tests/test_behaviors_persistence.py` needs the gitignored behavior datasets
and a document blacklist held outside the repository (9 errors, 1 failure), and
`tests/test_preregistration.py` plus one case in `tests/test_tables.py` check a
separate pre-registration document whose thresholds now live in §2 and §3 of
this file (6 failures). Everything else passes, including all three gates.

| Gate | Why it exists |
|---|---|
| Causality (`tests/test_causality.py`) | A causal encoder cannot see the future, which is what defines the architecture. A non-causal counter-test guards against the gate passing for the wrong reason. Both the BatchTopK and the threshold inference paths are covered. |
| K=1 identity (`tests/test_k1_identity.py`) | A `K=1` ConvSAE is bit-comparably a BatchTopK SAE on positions `G` at the fixed scale `c`. This is why `models/sae.py` is an independent dense implementation rather than a wrapper around `ConvSAE`: a shared code path would make the gate vacuous. Keep them independent. |
| Smoke (`scripts/slurm/90_smoke.sbatch`) | FVE > 0.5 on 1M tokens before the grid burns GPU-hours; the grid depends on it with `afterok`. |

Beyond the fixtures, the identity gate also runs on a *trained* pair, comparing
FVE, trace L0, effective L0 and alive fraction over `G` on the same batches and
the same scale (tolerance 1e-4, and 1e-6 for alive fraction). It writes
`k1_identity_passed` into each run's `metrics.json` and exits 1 on failure:

```bash
python -m stsae.evaluate --k1-identity --results "$STSAE_RESULTS" --acts "$STSAE_ACTS" \
  --runs batchtopk-K1-M16384-k20-s0 conv-K1-M16384-k20-s0
```

`eval/motifs.py:taxonomy` is the early-warning system for the project's main
risk: if >90% of Conv kernels classify as `onset`, the temporal capacity is
unused. For K > 1 it prints a warning and exits 1 after writing the report;
training prints the same warning on its first checkpoint, which is when to look.
K = 1 is reported as a control, and does classify as 100% onset, as it must.

Every experiment in `docs/` carries its own pair of checks in the same spirit:
a known-answer case fixed before the run and a must-fail case. A gate is never
weakened to make a run pass.

## 8. Who did what

| Owner | Stage | Directories |
|---|---|---|
| **Deepesh Parpani** | 1 (measurement, H1) | `src/stsae/measure/`, the behavior datasets, `results/stage1/`, `docs/stage1_evidence/`, the Stage 3 pilot side experiments |
| **Harish Srinivasan** | 2 (intervention, H2, H3) | `src/stsae/steer/`, the judge harness, the Stage 2 run and its release |
| **Sagnik Chatterjee** | 3 (discovery, H4) | `src/stsae/models/`, `data/`, `train/`, `eval/`, `configs/`, `scripts/`, `results/stage3/`, the report and the slides |

The split is by directory so the three of us touched disjoint code.
[`CHANGELOG.md`](CHANGELOG.md) has one entry per merged pull request with its
author; [`AGENTS.md`](AGENTS.md) and `.claude/` carry the review rules every
contributor (and coding agent) worked under.
