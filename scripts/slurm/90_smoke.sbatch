#!/bin/bash
#SBATCH --job-name=a-smoke
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
# 1M tokens, M=256, ~10 min. FVE must exceed 0.5 or something is wrong
# before the grid burns 90 A100-hours (PLAN.md 10).
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env.sh"
cd "$STSAE_REPO"

srun python -m stsae.train --config configs/base.yaml \
  --results "${STSAE_RESULTS}/smoke" \
  --set "data.root=${STSAE_ACTS}" "train.total_tokens=1000000" \
        "model.n_atoms=256" "model.k=5" "model.kernel_width=4" \
        "wandb.enabled=false" "tag=smoke"
