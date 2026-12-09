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
# Activation cache: Pythia-160m layer 8, bf16. 150M tokens (~230 GB, Stage 3)
# by default; STSAE_CACHE_TOKENS picks the 50M one (~77 GB, Stage 1 go/no-go).
# Each array task writes a disjoint range of shards (PLAN.md 4.1).
#
#   mkdir -p logs/cache && sbatch scripts/slurm/00_cache_acts.sbatch
#   STSAE_CACHE_TOKENS=50000000 sbatch scripts/slurm/00_cache_acts.sbatch   # -> $STSAE_ACTS_50M
#   bash scripts/slurm/pipeline.sh          # this, then check / smoke / grid / eval
#
# Then 05_check_acts.sbatch (same STSAE_CACHE_TOKENS) writes manifest.json and
# runs the #3 gate. Same seed + shard size => the 50M cache is shard-for-shard
# the prefix of the 150M one.
#
# CHECK THE /work QUOTA FIRST. Only task 0 writes meta.json, so a task-0 failure
# leaves a cache every later job rejects: 05_check_acts.sbatch catches that.
# This partition is gpu-preempt and the job is NOT resumable -- a preempted task
# restarts its shard range from scratch. Use --partition=gpu if it keeps dying.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
stsae_cuda
stsae_activate
cd "$STSAE_REPO"

N_TASKS=${SLURM_ARRAY_TASK_COUNT:-8}
TOKENS=${STSAE_CACHE_TOKENS:-150000000}
# The second-model cache (#34) is the same job with three variables changed, not
# a second copy of this file: STSAE_CACHE_MODEL / _LAYER / _NAME.
MODEL=${STSAE_CACHE_MODEL:-EleutherAI/pythia-160m}
LAYER=${STSAE_CACHE_LAYER:-8}
NAME=${STSAE_CACHE_NAME:-pythia160m-L8}
OUT="$STSAE_ACTS_ROOT/${NAME}-$((TOKENS / 1000000))M"
python -m stsae.cache_acts \
  --model "$MODEL" \
  --layer "$LAYER" \
  --tokens "$TOKENS" \
  --window-len 256 \
  --out "$OUT" \
  --n-tasks "$N_TASKS" \
  --task-id "${SLURM_ARRAY_TASK_ID:-0}"
