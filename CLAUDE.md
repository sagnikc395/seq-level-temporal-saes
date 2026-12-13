# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research codebase (CS690S, 3-person team) for **multi-position representations
in language models**: measuring whether a behavior's information is spread over
several token positions, steering it with a different direction per position,
and discovering the same structure without labels with a causal 1D Conv-SAE.

`proposal/690SProjectProposal.pdf` is the submitted proposal. `PLAN.md` is the
authoritative design document — section numbers in code comments
(`PLAN.md 3.3`, …) point back into it, and it is the place to check before
changing a design decision. `TICKETS.md` maps every open piece of work to a
GitHub issue and an owner. `README.md` is the runbook.

Three stages, three hypotheses:

- **Stage 1 / H1** (`measure/`) — the information gap
  `Δ_K(y) = A(window) − max_τ A(single)`, always reported against a matched
  control probe (best single position + K−1 positions from an unrelated
  document). Plus the unlabelled versions: lag lift `C_ij(τ)`, the
  context-correction replication, and the epiplexity go/no-go for Stage 3.
- **Stage 2 / H2, H3** (`steer/`) — eight steering arms at one norm budget;
  `R_τ = cos(x_steer − x_clean, w_τ)` after first-slice-only injection.
- **Stage 3 / H4** (`models/`, `data/`, `train/`, `eval/`) — the causal
  Conv-SAE whose kernels are K-step motifs, vs a matched BatchTopK SAE.

## Commands

Laptop/CI (no GPU, no cluster account):

```bash
uv sync --extra dev
uv run python scripts/make_fixture.py --synthetic   # build tests/fixtures/tiny_acts.npz
uv run pytest -q
uv run pytest tests/test_k1_identity.py             # one file
uv run pytest tests/test_causality.py::test_noncausal_encoder_does_see_the_future
uv run python analysis/make_tables.py --stage 1 --results results --out /tmp/tables
uv run python analysis/make_tables.py --stage 3 --results tests/fixtures/results --out /tmp/tables
```

Training / eval entry points (all sbatch scripts are thin wrappers over these):

```bash
python -m stsae.train --config configs/base.yaml [--grid configs/grid.yaml --index N] \
  --results "$STSAE_RESULTS" --set data.root=... train.max_steps=100
python -m stsae.cache_acts --out "$STSAE_ACTS" --n-tasks 8 --task-id 0
python -m stsae.evaluate --results "$STSAE_RESULTS" --acts "$STSAE_ACTS"
```

For the shared Unity grid, configure the scratch path and prepare the shared
venv as described in [the runbook](README.md#cluster-unity--slurm). From a
**login node**, use the launchers below.

```bash
bash scripts/slurm/pipeline.sh --dry-run    # whole chain, 100-step grid
bash scripts/slurm/pipeline.sh              # cache -> check -> smoke -> grid -> eval -> tables
bash scripts/slurm/train_grid.sh headline   # just part of the grid
python scripts/slurm/gridinfo.py            # every row + state + progress
```

The `.sbatch` files still submit directly, but `mkdir -p` their log dir first:
slurm needs the `-o` directory to exist at submission or output lands in the
repo root. `scripts/slurm/_ladder.sh` holds partitions, constraints and per-row
sizing; `preflight.sh` is the fatal/warn check the launcher runs first.
There is no linter or formatter configured.

## The three standing gates

Before trusting any number (`README.md`, `PLAN.md 8`):

- `pytest tests/test_causality.py` — a causal encoder cannot see the future. It
  *defines* the architecture; the non-causal counter-test guards against it
  passing for the wrong reason. Both the BatchTopK and the threshold inference
  path are covered.
- `pytest tests/test_k1_identity.py` — a `K=1` ConvSAE is bit-comparably a
  BatchTopK SAE **on positions `G`, at the fixed scale `c`**. This is why
  `models/sae.py` is an independent dense implementation rather than a wrapper
  around `ConvSAE`: a shared code path would make the gate vacuous. Keep them
  independent.
- `sbatch scripts/slurm/90_smoke.sbatch` — FVE > 0.5 on 1M tokens before the
  grid burns GPU-hours.

Per-ticket gates add a known-answer case and a must-fail case on top. A gate is
never weakened to pass; a failing gate keeps its issue open with the failure
recorded.

## How agents work here (ponytail)

`.claude/skills/ponytail*` and `.agents/rules/ponytail.md` are vendored from
[DietrichGebert/ponytail](https://github.com/DietrichGebert/ponytail) and are
**on by default for every agent session in this repo**
(`.claude/skills/UPSTREAM.ponytail.md` has the pin and the update command).
Research code rots by accretion: a wrapper per experiment, a config flag per
seed, a near-copy of a loader. The rules say the opposite — the smallest change
that fully solves the task, reuse before addition, deletion before abstraction,
no option nobody asked for.

Three things follow, and they are not optional:

- **Write lazy, finish completely.** Lazy is about the *solution*, never the
  change: the callers, the tests and the fixtures your change breaks are part
  of it. New non-trivial logic leaves one small test — which here means a
  known-answer case and a must-fail case, same as every ticket gate.
- **A deliberate shortcut gets a comment**, in exactly this form:
  `shortcut: <the limit>, <when to upgrade>`. `/ponytail-debt` collects them
  into a ledger, so a deferral cannot quietly become permanent. A marked
  shortcut is a decision, not a review finding.
- **Review before merging into `main`.** Run `/ponytail-review` on the branch
  (or `/ponytail-review <PR link>`) and resolve or answer every *Must fix*.
  `/ponytail-audit` is the same pass over a whole directory — run it on your own
  stage directory at the end of a sprint, not on someone else's.

The one thing the rules must never trade away here is a **control**. Dropping a
baseline, a matched control probe, or a norm match is not simplification: it is
the thing that makes a number unfalsifiable (`CONTRIBUTOR_TASKS.md` §1). Drop a
behavior, a layer or a seed instead. Likewise the three standing gates above,
and `models/sae.py` staying an independent implementation of `ConvSAE` at
`K=1` — that duplication is the gate, so merging the two is not a lean win.

## Architecture

Data flow: Pile → contiguous windows (`data/windows.py`) → activation shards on
cluster scratch (`cache_acts.py` / `data/activations.py`) → training
(`train/loop.py`) → `results/<run_id>/` → `evaluate.py` →
`analysis/make_tables.py` → LaTeX. Stages 1 and 2 read the same activation
shards plus `data/behaviors/*.jsonl`.

Four things determine most of the code:

**Windows, not tokens.** Convolution needs contiguous sequences, so shuffling
happens at the *window* level everywhere (`CachedShardLoader`). Any change that
shuffles tokens breaks the premise — except the deliberate `shuffle_tokens`
flag, which shuffles *within* a window and exists only for the epiplexity
comparison. `build_loader(cfg)` dispatches on `cfg.data.kind`: `cached`
(cluster) | `onthefly` (fallback) | `tensor` (laptop, over the fixture).

**Positions are `x_s = c·h_{s+1}` and metrics live on `G`.** Position 0 is the
attention sink and is dropped, so SAE index `s` is original position `p = s+1`.
Every model at every `K ≤ K_max`, including `K=1`, trains and evaluates on
`G = {s : 14 ≤ s ≤ 254}` (`B = 2·K_max − 2 = 14`, `|G| = 241`). Burn-in
positions still go through the encoder and compete in sparsity selection, and
are excluded from the loss and from every metric. One `burn_in_mask` helper —
never a second copy (`PLAN.md 3.3`).

**Three sparsity numbers, all measured.** `trace_l0` = active traces per
position (≈ `k`); `effective_l0` = `(m, τ)` pairs writing to an output position
(≈ `k·K`); and the mean write count `n_s` over `G`, which must land within ±10%
of the baseline's 20 or the run aborts. Arms are matched on *effective* L0, and
all three appear in every table. Never report or assume one in place of another
(`models/sparsity.py`, `PLAN.md 3.3`).

**Accounting rules live in config resolution.** `train/config.py:resolve_derived`
turns the sentinel strings in `configs/base.yaml` into numbers, so a grid row
only names `K`: `n_atoms: param_matched` → `16384 // K`, `feature_matched` →
`16384`, `k: matched` → `20 / K` (fractional when K does not divide 20 --
BatchTopK pools over the batch, and `round()` would cost K=8 a fifth of its
write budget).

Three arms share one `SAEOutput` and one `[B, M, L]` activation convention
(`models/__init__.py:ARMS` → `build_model`, which silently drops config keys an
arm doesn't use, so one flat YAML block configures all of them):
`batchtopk` (baseline), `tsae` (reimplemented T-SAE, a `BatchTopKSAE` subclass
adding a temporal contrastive term — see the caveat in its docstring), `conv`
(`ConvSAE`, the contribution). In `ConvSAE`, encoder padding is left-only
(`pad_left = K-1`) while the decoder crop offset is 0, because a motif is
written *forward* from its firing position. Training-time BatchTopK selects
across a whole batch and is therefore **not** causal; inference uses one global
threshold `θ` and is.

## Conventions that will bite

- **`configs/grid.yaml` is append-only.** The row index is the SLURM array id
  and the contract with jobs already queued. Never reorder or delete rows
  mid-sprint; `runs: []` at the bottom is where new rows go.
- **`results/<run_id>/` is a frozen schema** (`config.yaml`, flat
  `metrics.json`, `dictionary.safetensors` with `W_enc [M,d,K]` / `W_dec [M,K,d]`
  / `threshold`, `ckpt/step_*.pt` first and latest two). `analysis/make_tables.py` and
  `eval/core.py:load_run` read only this. Changing it breaks both plus the
  `tests/fixtures/results/dummy-*/` dirs that laptop development builds against.
  Stage CSVs under `results/stage{1,2,3}/` are frozen the same way
  (`results/SCHEMA.md`, enforced by `analysis/make_tables.py:SCHEMA` and
  `tests/test_tables.py`): a missing, extra or duplicate column is rejected by
  name. `results/` holds measured numbers only; the example CSV for each of
  those paths lives under `tests/fixtures/results/` in the same layout, and is
  what lets Stage 1, 2 and 3 table code be written before any run finishes.
- **`data/behaviors/*.jsonl` is the Stage 1 → Stage 2 contract**
  (`data/behaviors.py`): `{text, token_ids, span, label, behavior, doc_id}`.
  Generated files are gitignored; `example_handwritten.jsonl` is committed so
  both stages can work before any pipeline exists.
- **Every steering arm is norm-matched at the registry boundary**
  (`steer/arms.py`). A win that could be explained by injection magnitude is
  not a result.
- Resume is the default path, not a flag. The grid runs on `gpu-preempt` with
  `--requeue`; checkpoint dirs are keyed by array job id so a requeue resumes.
  Use `--no-resume` only deliberately.
- Decoder kernels are kept at unit Frobenius norm; the gradient is projected
  orthogonal to each kernel first (`project_decoder_grad_`) so Adam doesn't
  spend its budget on a norm that is immediately discarded. Both calls bracket
  `opt.step()` in the loop — keep that ordering.
- Compute nodes have no outbound internet: wandb is offline, synced later from
  a login node via `scripts/sync_wandb.sh`.
- Do a dry run before any grid submit:
  `sbatch --array=0-1 --export=ALL,STSAE_MAX_STEPS=100 scripts/slurm/10_train.sbatch`.

## Ownership and what is missing

Split by stage, so the three owners touch disjoint directories (`PLAN.md 6`):

| Owner | Stage | Owns |
|---|---|---|
| **Deepesh** (`deepeshparpani`) | 1 — measurement, H1 | `measure/`, the behavior datasets, `results/stage1/` |
| **Harish** (`Sykarius`) | 2 — intervention, H2/H3 | `steer/`, the judge harness, `results/stage2/` |
| **Sagnik** (`sagnikc395`) | 3 — discovery, H4 | `models/`, `data/`, `train/`, `eval/`, `configs/`, `scripts/`, `results/stage3/` |

All three stages are implemented; what differs is what has been **run**.
`WHERE_WE_ARE.md` 3 is the per-experiment status and `TICKETS.md` is the issue
index. Measured today: Stage 1's gap and epiplexity CSVs, and the 57 trained
runs under `results/baseline_repro/`. Stage 2 is built, tested and **never
scored** — there is no behavior dataset of real records and no driver — so
`results/stage2/` is empty. Arm 7, the Conv-SAE kernel schedule (#24), was never
implemented and is cut, so `config.py:ARMS` numbers 1-6 and 8.

`eval/motifs.py:taxonomy` is the early-warning system for the project's main
risk: if >90% of Conv kernels classify as `onset`, the temporal capacity is
unused and the premise is in trouble. Run it on the *first* checkpoint of a new
configuration, not the last.
