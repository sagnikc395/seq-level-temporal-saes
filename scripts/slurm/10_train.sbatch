#!/bin/bash
#SBATCH --job-name=stsae-train
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|vram40
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --array=0-35%8
#SBATCH --output=logs/train/%x-%A_%a.out
#
# One array task = one row of configs/grid.yaml ($SLURM_ARRAY_TASK_ID).
#
# PREFERRED ENTRY POINT is the launcher, which sizes each row, skips finished
# ones, passes --account, and creates the log dir:
#
#     bash scripts/slurm/train_grid.sh --dry-run     # always first
#     bash scripts/slurm/train_grid.sh headline
#
# Submitting this file directly still works and is sometimes what you want
# (one row, your own resources), but slurm needs the -o directory to exist
# AT SUBMISSION or the output lands in the repo root:
#
#     mkdir -p logs/train
#     sbatch --array=12 scripts/slurm/10_train.sbatch
#     STSAE_MAX_STEPS=100 sbatch --array=0-1 --export=ALL scripts/slurm/10_train.sbatch
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
stsae_cuda
stsae_activate
cd "$STSAE_REPO"

EXTRA=()
if [ -n "${STSAE_MAX_STEPS:-}" ]; then
  EXTRA+=(--set "train.max_steps=${STSAE_MAX_STEPS}" "wandb.enabled=false" "tag=dryrun")
fi

# Checkpoint dir is keyed by the ARRAY JOB id (stable across requeues) and the
# task id, so `--requeue` on gpu-preempt resumes instead of restarting.
export STSAE_CKPT="${STSAE_CKPT_ROOT}/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"

echo "node=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} row=${SLURM_ARRAY_TASK_ID:-0} ckpt=$STSAE_CKPT"
python scripts/slurm/gridinfo.py --select "${SLURM_ARRAY_TASK_ID:-0}" --no-squeue || true  # which row is this?

srun python -m stsae.train \
  --config configs/base.yaml \
  --grid configs/grid.yaml \
  --index "${SLURM_ARRAY_TASK_ID:-0}" \
  --results "$STSAE_RESULTS" \
  --ckpt-dir "$STSAE_CKPT" \
  --set "data.root=${STSAE_ACTS}" "wandb.dir=${WANDB_DIR}" "${EXTRA[@]+"${EXTRA[@]}"}"
