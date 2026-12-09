#!/bin/bash
#SBATCH --job-name=stsae-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval/%x-%j.out
# Core metrics + motif taxonomy for every finished run. Short; interleaves
# fine around the long training array (PLAN.md 4.3).
#
#   mkdir -p logs/eval && sbatch scripts/slurm/20_eval_core.sbatch
#   STSAE_RUNS="conv-K4-M4096-k5-s0" sbatch --export=ALL scripts/slurm/20_eval_core.sbatch
#
# Queued automatically after the grid by  CHAIN_EVAL=1 bash scripts/slurm/train_grid.sh
# Idempotent: evaluate.py merges into each run's metrics.json, so rerunning is safe.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
stsae_cuda
stsae_activate
cd "$STSAE_REPO"

python -m stsae.evaluate \
  --results "$STSAE_RESULTS" \
  --acts "$STSAE_ACTS" \
  --model EleutherAI/pythia-160m \
  --layer 8 \
  --n-batches 64 \
  ${STSAE_RUNS:+--runs $STSAE_RUNS}
