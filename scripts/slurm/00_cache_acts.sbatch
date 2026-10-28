#!/bin/bash
#SBATCH --job-name=stsae-cache-acts
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-7
#SBATCH --output=logs/cache/%x-%A_%a.out
# Activation cache: 150M tokens of Pythia-160m layer 8, bf16, ~230 GB.
# Each array task writes a disjoint range of shards (PLAN.md 4.1).
#
#   mkdir -p logs/cache && sbatch scripts/slurm/00_cache_acts.sbatch
#   bash scripts/slurm/pipeline.sh          # this, then check / smoke / grid / eval
#
# CHECK THE /work QUOTA FIRST. Only task 0 writes meta.json, so a task-0 failure
# leaves a cache every later job rejects: 05_check_acts.sbatch catches that.
# This partition is gpu-preempt and the job is NOT resumable -- a preempted task
# restarts its shard range from scratch. Use --partition=gpu if it keeps dying.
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
