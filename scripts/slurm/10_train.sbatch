#!/bin/bash
#SBATCH --job-name=a-train-grid
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --array=0-36%8
#SBATCH --output=%x-%A_%a.out
# The headline grid. $SLURM_ARRAY_TASK_ID indexes a row of configs/grid.yaml.
#
# DRY RUN FIRST, EVERY TIME (PLAN.md 10):
#   sbatch --array=0-1 --export=ALL,STSAE_MAX_STEPS=100 scripts/slurm/10_train.sbatch
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env.sh"
cd "$STSAE_REPO"

EXTRA=()
if [ -n "${STSAE_MAX_STEPS:-}" ]; then
  EXTRA+=(--set "train.max_steps=${STSAE_MAX_STEPS}" "wandb.enabled=false" "tag=dryrun")
fi

# Checkpoint dir is keyed by the ARRAY JOB id (stable across requeues) and the
# task id, so `--requeue` resumes instead of restarting.
export STSAE_CKPT="${STSAE_CKPT_ROOT}/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"

srun python -m stsae.train \
  --config configs/base.yaml \
  --grid configs/grid.yaml \
  --index "${SLURM_ARRAY_TASK_ID:-0}" \
  --results "$STSAE_RESULTS" \
  --ckpt-dir "$STSAE_CKPT" \
  --set "data.root=${STSAE_ACTS}" "wandb.dir=${WANDB_DIR}" "${EXTRA[@]}"
