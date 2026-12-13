# Beyond Single-Position Interventions

Measuring, steering, and discovering **multi-position** representations in
language models. 

## Authors 
Deepesh Parpani · Harish Srinivasan · Sagnik Chatterjee
(CS690S).

## About 
Most activation interventions change the model at one token position; many
behaviors play out over several. We measure whether the information is really
spread out (**Stage 1**), steer with a different direction per position
(**Stage 2**), and look for the same structure without labels using a causal
1D Conv-SAE (**Stage 3**).

- `proposal/690SProjectProposal.pdf` — the submitted proposal
- `PLAN.md` — the design document code comments point at
- `TICKETS.md` — who owns what, the issue for each piece, and the
  `Needs` / `Blocks` graph that says what has to land first
- `PREREGISTRATION.md` — the thresholds and decision rules for H1–H4,
  frozen before the numbers land, with an amendment log
- `CONTRIBUTOR_TASKS.md` — per-person working guide: for every issue, what is
  actually being asked, why the paper needs it, and how to make the gate pass
- this file — the runbook

## Laptop (no GPU, no cluster account)

```bash
uv sync --extra dev
uv run python scripts/make_fixture.py --synthetic   # tests/fixtures/tiny_acts.npz
uv run pytest -q
```

Everything develops against `tests/fixtures/tiny_acts.npz` and the committed
`tests/fixtures/results/dummy-*/` runs. No ticket in `TICKETS.md` blocks on a cluster run or
on another person.

## Cluster (Unity / SLURM)

Submit jobs from the repository root. The Pythia pilot prepares its own
environment in the checkout. The shared grid jobs use a virtual environment
and activation caches on shared scratch.

### Pythia pilot with repository-only write access

From the Unity checkout, submit the pilot directly:

```bash
sbatch scripts/slurm/91_pythia_pilot.sbatch
```

The CPU setup job uses a verified hook-9 cache at `.cache/pythia-pilot-acts/`
or reuses a cache from `results/pilot/*/acts/`. With neither a cache nor staged
JSONL, it stages the pinned Pythia snapshot and streams about 2M tokens from
the pinned Pile training shard `train/00.jsonl.zst` into
`.cache/pile-pilot-<setup-job-id>.jsonl` using `curl` and `zstd`. The GPU job
builds the activation cache under `results/pilot/<gpu-job-id>/acts/`.
To provide your own data, use `data/pile-pilot.jsonl` and
`data/pile-pilot.revision` (its upstream commit SHA), or set `PILOT_ACTS` or
`PILOT_TEXT` with `PILOT_DATASET_REVISION`.

If your account needs to be explicit, put `--account=YOUR_ACCOUNT` before the
script path. The setup job passes its account to the GPU job. Setup writes
`pythia-pilot-setup-<job-id>.out` in the checkout root and prints the GPU job
ID and log path after successful setup. GPU outputs go to
`results/pilot/<gpu-job-id>/`. To check either job after it leaves the queue,
use `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed`.

### 1. The whole thing as one dependency chain

For the shared jobs, export `STSAE_PI` with your Unity PI account on the login
node. The default shared root is `/work/$STSAE_PI/stsae`. Set `STSAE_ROOT`
to use a different writable shared path. A directly submitted batch job can
also derive the default root from its Slurm account. Submit
`scripts/slurm/uv_sync.sbatch` once and wait for it to finish before launching
jobs that use the shared environment.

```bash
mkdir -p logs/misc
sbatch scripts/slurm/uv_sync.sbatch
```

Once the environment job completes, submit the chain.

```bash
bash scripts/slurm/pipeline.sh --dry-run    # same chain, 100-step grid
bash scripts/slurm/pipeline.sh              # cache -> check -> smoke -> grid -> eval -> tables -> sync
bash scripts/slurm/pipeline.sh --from smoke # cache already built and checked
```

Each stage waits on the one before it. The smoke job exits non-zero when
FVE ≤ 0.5, and the grid depends on it with `afterok`, so a bad smoke run stops
the chain instead of costing ~90 A100-hours.

### 2. The grid on its own

```bash
bash scripts/slurm/train_grid.sh --dry-run   # 2 rows, 100 steps, no wandb — ALWAYS FIRST
bash scripts/slurm/train_grid.sh headline    # the K sweep (rows 6–20)
bash scripts/slurm/train_grid.sh             # everything not already done
bash scripts/slurm/train_grid.sh baselines 21-35
```

Selectors are block names from `configs/grid.yaml` (`baselines`, `headline`,
`pareto`), bare indices, or `lo-hi` ranges, mixed freely.

The launcher runs `preflight.sh`, drops rows that already finished, sizes each
row from `_ladder.sh` (so one 96 GB row doesn't size all 36), passes `--account`
and a log directory that exists, and submits one array per size class.

| Option | Effect |
|---|---|
| `FORCE=1` | also resubmit finished rows |
| `PRINT_ONLY=1` | show the `sbatch` commands, submit nothing |
| `NO_PREFLIGHT=1` | skip the preflight checks |
| `DEPEND=<jobid>` | start only after that job succeeds |
| `CHAIN_EVAL=1` | queue eval + tables afterwards |
| `STSAE_PARTITION=gpu` | not `gpu-preempt` (no requeue, longer queue wait) |
| `STSAE_THROTTLE=4` | max concurrent array tasks (default 8) |
| `STSAE_MEM` / `STSAE_TIME` | override the ladder for this submit |
| `STSAE_CONSTRAINT='vram80'` | GPU feature constraint |

### 3. Individual jobs

```bash
mkdir -p logs/cache logs/train logs/eval logs/misc logs/gemma   # slurm needs -o dirs to exist AT SUBMIT

sbatch scripts/slurm/uv_sync.sbatch        # build the shared venv off the login node
sbatch scripts/slurm/00_cache_acts.sbatch  # 8-task array, ~230 GB (check the /work quota)
sbatch scripts/slurm/05_check_acts.sbatch  # manifest.json + the #3/#45 gate + $STSAE_RESULTS/ACTS_CHECK.md
STSAE_CACHE_TOKENS=50000000 sbatch scripts/slurm/00_cache_acts.sbatch   # the 50M cache (Stage 1 go/no-go)
STSAE_CACHE_TOKENS=50000000 sbatch scripts/slurm/05_check_acts.sbatch
sbatch scripts/slurm/90_smoke.sbatch       # 1M tokens, FVE must exceed 0.5
sbatch --array=12 scripts/slurm/10_train.sbatch
sbatch scripts/slurm/20_eval_core.sbatch
sbatch scripts/slurm/30_tables.sbatch
sbatch scripts/slurm/35_sync.sbatch       # copy compact run files off scratch

# Second model (#34, stretch): its own cache, its own results root, one job for
# the three runs + the K=1 identity gate + metrics + tables.
STSAE_CACHE_MODEL=google/gemma-2-2b STSAE_CACHE_LAYER=12 \
  STSAE_CACHE_NAME=gemma2-2b-L12 STSAE_CACHE_TOKENS=37500000 \
  sbatch scripts/slurm/00_cache_acts.sbatch
sbatch scripts/slurm/40_gemma.sbatch

scripts/sync_wandb.sh                      # LOGIN node only — compute nodes have no internet
```

**If you submit a `.sbatch` by hand, `mkdir -p` its log directory first.** slurm
needs the `-o` directory to exist at submission time; otherwise the output
lands in `slurm-<jobid>.out` in the repo root and you get 36 stray files with
no idea which row failed. The launchers do this for you.

Run a one-off command through the shared environment with
`sbatch scripts/slurm/run.sbatch`. For example, pass
`-m stsae.data.activations --verify /path/to/activation-cache` to verify a cache.

### Watching it

Use the shared venv's Python and pass `--results` when watching runs stored on
shared scratch.

```bash
shared_root="${STSAE_ROOT:-/work/$STSAE_PI/stsae}"
"$shared_root/venv/bin/python" scripts/slurm/gridinfo.py --results "$shared_root/results"
squeue -u $USER
scancel --name=stsae-train
```

`gridinfo.py` is the one place that maps a grid index to a run: it reads
`metrics.json` for finished rows, `squeue` for live ones, and the last JSON
line the training loop printed for in-flight progress.

### Day-1 cluster facts to check once

Check Unity's partitions, GPU constraints, and billing account before the first
shared-grid submission. Set `STSAE_PARTITION`, `STSAE_CONSTRAINT`, or
`STSAE_ACCOUNT` in the login shell to override the launcher defaults.

```bash
sinfo -o "%20P %10l %N" | sort -u                       # partitions
sinfo -o "%20N %40f"    | sort -u                       # constraint/feature names
sacctmgr show assoc user=$USER format=account,partition # your billing account
```

## Tinker credits — what they can and cannot buy here

[Tinker](https://tinker-docs.thinkingmachines.ai/) is a *training and sampling*
API over hosted open-weight models: `forward_backward` (cross-entropy /
importance-sampling / PPO), a gradient-free `forward`, `optim_step`, `sample`,
`save_state`, with LoRA as the only tuning path. Both `forward` and `sample`
return per-token logprobs (`prompt_logprobs` for the prompt side).

**It does not expose hidden states, and it has no hooks.** That rules out the
spine of this project, so none of the following moves off Unity:

- `cache_acts.py` / `data/activations.py` need the residual stream of
  `EleutherAI/pythia-160m` at a chosen layer. No activations, no shards.
- Stage 3 trains *our* architecture (`models/conv_sae.py`), not a LoRA on
  someone's hosted model.
- Stage 2 injection (`steer/inject.py`) adds `w_τ` into the residual stream
  mid-generation. No hooks, no steering.

What credits *are* worth spending on is everything the project measures in
**sampled tokens** rather than GPU-hours:

| Use | Where | Why Tinker |
|---|---|---|
| Behavior dataset generation | `data/behaviors/*.jsonl`, Stage 1 | `sample` a strong instruct model for pos/neg documents across the 3–4 behaviors plus the AxBench negative control. Unblocks Deepesh with no cluster account and no cache — `data/behaviors/` holds only its `README.md` today. |
| Judge harness | `steer/judge.py`, `results/stage2/` | AxBench-style success + fluency grading is pure sampling. A pinned open-weight judge is nameable and re-runnable, which is exactly what PLAN.md 219 asks for ("report judge identity"). |
| Second judge for agreement | same | Cheap enough to grade every arm twice on different model families and report the correlation instead of trusting one grader. |
| Fine-tuned judge | same | LoRA on a few hundred hand-labelled items, `save_state` for a frozen judge checkpoint, so the per-ticket known-answer gate stays reproducible across the semester. |
| Steering arm 8 (prompting) | `steer/arms.py` | The prompting baseline is generation-only — no injection — so it can run entirely on Tinker while the other seven arms wait on the cluster. |
| Multi-token build-up sanity check | `measure/` scratch | `prompt_logprobs` over a behavior span, on a model much larger than Pythia-160m, shows whether the behavior has per-token build-up at all before any probe is fit. |

**Epiplexity: a companion, not a substitute.** The go/no-go in PLAN.md 3.1 is
area-under-loss-curve for Conv-SAEs on residual windows, ordered vs
`shuffle_tokens`. Tinker can run the same *shape* of experiment on a hosted LM
(`forward_backward` + `optim_step` with `cross_entropy`, intact vs shuffled
windows, compare the two loss-curve areas) without booking a GPU. It answers
"does token order carry structure a bounded learner can extract", which is the
underlying question — but it is a different learner on different inputs, so it
is a supporting measurement. Do not write it into `results/stage1/` as the
epiplexity number.

Not worth trying: anything that needs a direction, a probe, or a reconstruction
— those all start from activations.

## Agent review (ponytail)

This repo ships the [ponytail](https://github.com/DietrichGebert/ponytail) rules
to every contributor, vendored and pinned: `.claude/skills/` for Claude Code,
`.agents/rules/ponytail.md` for agents that read a rules file (Cursor, Copilot,
Codex, …). Nothing to install.

| Command | What it does |
|---|---|
| `/ponytail [lite\|full\|ultra\|off]` | set how hard the lazy rules push; `full` is the default and is already on |
| `/ponytail-review` | review the branch before a PR into `main`; takes `uncommitted`, `staged`, `branch` or a PR link |
| `/ponytail-audit` | the same pass over a whole directory — your own stage, end of sprint |
| `/ponytail-debt` | collect every `shortcut: <limit>, <when to upgrade>` comment into a ledger |

Run the [Ponytail pre-review](AGENTS.md#ponytail-pre-review) before handing
off a change or requesting PR review. Address or explain every **Must fix**
finding, preserve experimental controls, and run the applicable gates below.

## The three standing gates

| Gate | Command |
|---|---|
| A causal encoder cannot see the future (defines the architecture) | `pytest tests/test_causality.py` |
| K=1 reduces exactly to BatchTopK, on positions `G` | `pytest tests/test_k1_identity.py` |
| Smoke run FVE > 0.5 before the grid | `sbatch scripts/slurm/90_smoke.sbatch` |

Every ticket has its own gate on top of these, with a known-answer case and a
must-fail case (PLAN.md 8).

To check a trained K=1 pair, pass the two run directory names and their
activation cache to the same evaluator:

```bash
python -m stsae.evaluate --k1-identity --results "$STSAE_RESULTS" --acts "$STSAE_ACTS" \
  --runs batchtopk-K1-M16384-k20-s0 conv-K1-M16384-k20-s0
```

The fixture tests compare codes and reconstructions with shared weights. The
CLI compares the trained dictionaries' FVE, trace L0, effective L0, and alive
fraction over `G`, using the same batches and the cache's fixed scale for both
runs. Use matching seeds, training step counts, dictionary sizes, sparsity
targets, and burn-in settings. The absolute tolerances are `1e-4` for FVE and
both L0 metrics and `1e-6` for alive fraction, carried over from the CPU gate.
The CLI writes `k1_identity_passed` to each run's `metrics.json` and exits with
status 1 if a metric fails.

## Accounting, in one place

`configs/base.yaml` holds the matching rules, resolved by
`train/config.py:resolve_derived`, so a grid row only names `K`:

- `model.n_atoms: param_matched` → `16384 // K` (equal parameter count)
- `model.n_atoms: feature_matched` → `16384` (labelled ablation)
- `model.k: matched` → `20 / K`, fractional when K does not divide 20 (equal
  effective per-token L0; the measured write count is checked to ±10%, #27)

Three numbers are **measured, never assumed**, and all three appear in every
table: `trace_l0` (active traces per position), `effective_l0` (`(m, τ)` pairs
writing to an output position), and the mean write count `n_s` over `G`, which
must land within ±10% of 20.

## Positions

`x_s = c · h_{s+1}`: position 0 is the attention sink and is dropped, so SAE
index `s` is original position `p = s+1`, `N = 255`. Every model at every
`K ≤ K_max`, **including K=1**, is trained and evaluated on

```
G = { s : 14 ≤ s ≤ 254 }        (B = 2·K_max − 2 = 14, |G| = 241)
```

Burn-in positions still go through the encoder and compete in sparsity
selection; they are out of every metric and out of the loss.

`c` is a **constant**, not a per-batch normalisation: one value per activation
cache, measured at cache time over the positions that survive the sink drop so
that `E‖x‖₂ = √d`, and recorded in `metrics.json` with `drop_sink` for every
run (`data.scale_c: null` takes that value; a number pins it). The loader
checks the two against each other on its first batch, so keeping the sink while
using the standard `c` is an error rather than a quietly different `x`. Convert
between `s` and `p` with `positions.index_to_position`, never by hand.

The cache also pins **what it was built from**: the dataset repo, config name,
revision and split, plus the model repo and revision, both revisions resolved to
commit shas at cache time and never a branch name ("The Pile" is no longer one
artifact and HF revisions move, so FVE and Δ_K are incomparable across a silent
change of either). `manifest.json` carries them, `metrics.json` copies them into
every run, `--verify` refuses a cache that names a moving revision, and
`data.pin.*` in the config refuses *at load* a cache built from anything other
than what the run names, by field and value. Null pins mean "any cache", which
is the default.

## Results schema (frozen)

For each training batch, the threshold estimator takes the smallest positive
activation kept by BatchTopK, or zero if none fire. The first positive estimate
initializes the scalar, and subsequent batches update its exponential moving
average with `model.threshold_beta` (default `0.999`). Training saves the final
value as `threshold`. Evaluation requires that tensor and uses its fixed value
at every position and for every batch. A code keeps its ReLU activation exactly
when it exceeds the threshold, so a threshold of zero gives ordinary ReLU.

```
results/<run_id>/
  config.yaml             # fully-resolved config
  metrics.json            # flat {metric: value}, includes seed + git_sha + provenance
  dictionary.safetensors  # W_enc [M,d,K], W_dec [M,K,d], b_enc, b_dec, threshold
  ckpt/step_*.pt          # first checkpoint and the latest two; resume uses the latest

results/stage1/{gap,epiplexity}.csv                      # frozen columns: results/SCHEMA.md
results/stage2/{arms,regeneration}.csv                   # unmeasured: Stage 2 was never scored
results/stage3/core.csv                                  # unmeasured here: see results/baseline_repro/
```

Measured today: `results/stage1/{gap,epiplexity}.csv` and the 57 trained runs
under `results/baseline_repro/` (`summary.md` is their table). The Stage 3 rows
have not been written into `stage3/core.csv` yet — that needs the full run
directories, which are on COOK; see `WHERE_WE_ARE.md` 5.

`analysis/make_tables.py` and `eval/core.py:load_run` read only this.
`make_tables.py --stage {1,2,3}` emits one LaTeX tabular per stage CSV, with
every cell copied verbatim, and rejects a CSV whose header does not match
`results/SCHEMA.md` — naming the column. `results/` holds measured numbers only;
a tiny example CSV is committed under `tests/fixtures/results/` for each of those
paths, so table code runs on a fresh checkout with no runs (`--results
tests/fixtures/results`; its rows carry `git_sha: example` and are warned about
like a dummy run).

## Stage 3 temporal use

```sh
uv run python -m stsae.evaluate --temporal-use --results results
uv run python -m stsae.evaluate --first-checkpoint --results results --runs RUN_ID
```

The first command reads finished dictionaries. The second reads the earliest
available checkpoint and works while the selected run is still training.
For a run with checkpoints on a separate scratch path, add `--ckpt-dir PATH`
with one run ID. Older runs may only have late checkpoints if training already
pruned the earlier files.

Both commands write `results/stage3/temporal_use.csv` and
`results/stage3/effective_duration.png`, replacing the previous report. The
figure pools kernel durations by width. With no explicit run selection, the
report uses dummy runs only when they are the sole inputs (`--results
tests/fixtures/results` on a laptop).
For K > 1, an onset fraction above 90%
prints a warning and gives the evaluation command exit status 1 after the
report is written. Training prints the same warning on its first checkpoint
and continues. K=1 is reported as a control.
