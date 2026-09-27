# Sequence-Level Temporal Sparse Coding (1D Conv-SAEs)

Dictionary atoms that are *temporal motifs* -- K-step trajectories through the
residual stream -- instead of single vectors. See `PLAN.md` for the full plan;
this README is the runbook.

## Laptop (no GPU, no Unity account)

```bash
uv sync --extra dev
uv run python scripts/make_fixture.py --synthetic   # until A commits real activations
uv run pytest -q
```

Everything in `eval/` and `analysis/` develops against `tests/fixtures/tiny_acts.npz`
and the committed `results/dummy-*/` dirs. Nothing here blocks on a cluster run.

## Unity

```bash
# once: edit STSAE_PI in env.sh, then
source env.sh

# 1. activation cache (~230 GB, 8-way array, ~4h)  -- check /work quota first
sbatch scripts/slurm/00_cache_acts.sbatch

# 2. smoke run: 1M tokens, M=256, ~10 min. FVE must exceed 0.5.
sbatch scripts/slurm/90_smoke.sbatch

# 3. DRY RUN the grid before the grid
sbatch --array=0-1 --export=ALL,STSAE_MAX_STEPS=100 scripts/slurm/10_train.sbatch

# 4. the grid (37 rows, 8 concurrent, gpu-preempt, requeue-safe)
sbatch scripts/slurm/10_train.sbatch

# 5. eval every finished run
sbatch scripts/slurm/20_eval_core.sbatch

# 6. tables + Pareto CSV
python analysis/make_tables.py --results "$STSAE_RESULTS" --out paper/tables

# from a LOGIN node only (compute nodes have no outbound internet):
scripts/sync_wandb.sh
```

Any sbatch job reproduces interactively -- they are all thin wrappers over
`python -m stsae.train --config ...`:

```bash
srun --partition=gpu-preempt --gres=gpu:1 --mem=64G --cpus-per-task=8 --pty bash
source env.sh
python -m stsae.train --config configs/base.yaml --grid configs/grid.yaml --index 6 \
  --results "$STSAE_RESULTS" --set "data.root=$STSAE_ACTS"
```

## The three gates

| Gate | Command |
|---|---|
| Causal masking (defines the architecture) | `pytest tests/test_causality.py` |
| **K=1 reduces exactly to BatchTopK** (1.3) | `pytest tests/test_k1_identity.py` |
| Smoke run FVE > 0.5 | `sbatch scripts/slurm/90_smoke.sbatch` |

## Sparsity accounting

`configs/base.yaml` resolves the matching rules from PLAN.md 1.1--1.2, so a grid
row only names `K`:

- `model.n_atoms: param_matched` -> `16384 // K` (equal parameter count)
- `model.n_atoms: feature_matched` -> `16384` (the labelled ablation)
- `model.k: matched` -> `round(20 / K)` (equal **effective** per-token L0)

Both L0s are measured, never assumed, and both appear in every table.

## Results schema (frozen -- `analysis/make_tables.py` reads only this)

```
results/<run_id>/
  config.yaml             # the fully-resolved config
  metrics.json            # flat {metric: value}, includes seed + git_sha
  dictionary.safetensors  # W_enc [M,d,K], W_dec [M,K,d], b_enc, b_dec, threshold
  ckpt/step_*.pt          # last two only; resume is the default path
```

## Not yet implemented

Owned by B and C, and not on A's critical path: `eval/probing.py` (k-sparse
probing, MMLU/spaCy labels), `eval/autointerp.py` (SAEBench explain+judge),
`eval/steering.py` (Bhalla protocol), and the `30_probe` / `40_autointerp` /
`50_clamp` sbatch scripts. `eval/clamping.py` has the mechanism and all five
control arms; it needs the generation harness and the judge around it.
