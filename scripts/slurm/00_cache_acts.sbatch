#!/bin/bash
#SBATCH --job-name=a-cache-acts
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-7
#SBATCH --output=%x-%A_%a.out
# Activation cache: 150M tokens of Pythia-160m layer 8, bf16, ~230 GB.
# Each array task writes a disjoint range of shards (PLAN.md 4.1).
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env.sh"
cd "$STSAE_REPO"

N_TASKS=${SLURM_ARRAY_TASK_COUNT:-8}
python -m stsae.cache_acts \
  --model EleutherAI/pythia-160m \
  --layer 8 \
  --tokens 150000000 \
  --window-len 256 \
  --out "$STSAE_ACTS" \
  --n-tasks "$N_TASKS" \
  --task-id "${SLURM_ARRAY_TASK_ID:-0}"
