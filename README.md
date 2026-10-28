# Beyond Single-Position Interventions

Measuring, steering, and discovering **multi-position** representations in
language models. Deepesh Parpani · Harish Srinivasan · Sagnik Chatterjee
(CS690S).

Most activation interventions change the model at one token position; many
behaviors play out over several. We measure whether the information is really
spread out (**Stage 1**), steer with a different direction per position
(**Stage 2**), and look for the same structure without labels using a causal
1D Conv-SAE (**Stage 3**).

- `proposal/690SProjectProposal.pdf` — the submitted proposal
- `PLAN.md` — the design document code comments point at
- `TICKETS.md` — who owns what, and the issue for each piece
- this file — the runbook

## Laptop (no GPU, no cluster account)

```bash
uv sync --extra dev
uv run python scripts/make_fixture.py --synthetic   # tests/fixtures/tiny_acts.npz
uv run pytest -q
```

Everything develops against `tests/fixtures/tiny_acts.npz` and the committed
`results/dummy-*/` runs. No ticket in `TICKETS.md` blocks on a cluster run or
on another person.

## Cluster (Unity / SLURM)

```bash
source env.sh                                       # modules, shared venv, STSAE_* paths

sbatch scripts/slurm/00_cache_acts.sbatch           # activation cache (check /work quota first)
sbatch scripts/slurm/90_smoke.sbatch                # 1M tokens, M=256 -- FVE must exceed 0.5
sbatch --array=0-1 --export=ALL,STSAE_MAX_STEPS=100 scripts/slurm/10_train.sbatch   # dry run
sbatch scripts/slurm/10_train.sbatch                # the grid (gpu-preempt, requeue-safe)
sbatch scripts/slurm/20_eval_core.sbatch            # eval every finished run

python analysis/make_tables.py --stage 3 --results "$STSAE_RESULTS" --out paper/tables
scripts/sync_wandb.sh                               # LOGIN node only -- compute nodes have no internet
```

Every sbatch script is a thin wrapper, so anything reproduces interactively:

```bash
srun --partition=gpu-preempt --gres=gpu:1 --mem=64G --cpus-per-task=8 --pty bash
source env.sh
python -m stsae.train --config configs/base.yaml --grid configs/grid.yaml --index 6 \
  --results "$STSAE_RESULTS" --set "data.root=$STSAE_ACTS"
```

## The three standing gates

| Gate | Command |
|---|---|
| A causal encoder cannot see the future (defines the architecture) | `pytest tests/test_causality.py` |
| K=1 reduces exactly to BatchTopK, on positions `G` | `pytest tests/test_k1_identity.py` |
| Smoke run FVE > 0.5 before the grid | `sbatch scripts/slurm/90_smoke.sbatch` |

Every ticket has its own gate on top of these, with a known-answer case and a
must-fail case (PLAN.md 8).

## Accounting, in one place

`configs/base.yaml` holds the matching rules, resolved by
`train/config.py:resolve_derived`, so a grid row only names `K`:

- `model.n_atoms: param_matched` → `16384 // K` (equal parameter count)
- `model.n_atoms: feature_matched` → `16384` (labelled ablation)
- `model.k: matched` → `round(20 / K)` (equal effective per-token L0)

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

## Results schema (frozen)

```
results/<run_id>/
  config.yaml             # fully-resolved config
  metrics.json            # flat {metric: value}, includes seed + git_sha
  dictionary.safetensors  # W_enc [M,d,K], W_dec [M,K,d], b_enc, b_dec, threshold
  ckpt/step_*.pt          # last two only; resume is the default path

results/stage1/*.csv  results/stage2/*.csv  results/stage3/*.csv   # see results/SCHEMA.md
```

`analysis/make_tables.py` and `eval/core.py:load_run` read only this.
