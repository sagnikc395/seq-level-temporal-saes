#!/usr/bin/env bash
# Single shared Unity environment. Everyone sources this; nobody hand-rolls
# their own (PLAN.md 6.3). `source env.sh` from the repo root.

# --- edit these two once, on day 1 -------------------------------------------
export STSAE_PI="${STSAE_PI:-pi_CHANGEME}"
export STSAE_ROOT="${STSAE_ROOT:-/work/${STSAE_PI}/stsae}"
# -----------------------------------------------------------------------------

export STSAE_ACTS_ROOT="${STSAE_ROOT}/acts"
export STSAE_ACTS="${STSAE_ACTS_ROOT}/pythia160m-L8-150M"       # Stage 3 grid (#30)
export STSAE_ACTS_50M="${STSAE_ACTS_ROOT}/pythia160m-L8-50M"    # Stage 1 epiplexity go/no-go (#16)
export STSAE_RESULTS="${STSAE_ROOT}/results"
# Second model (#34, stretch). Its own cache and its OWN results root: one
# results/ per model, because results/stage3/core.csv has no model column and a
# mixed root would pair a Gemma run against a Pythia one in the contrast table.
export STSAE_ACTS_GEMMA="${STSAE_ACTS_ROOT}/gemma2-2b-L12-37M"
export STSAE_RESULTS_GEMMA="${STSAE_ROOT}/results-gemma"
export STSAE_CKPT_ROOT="${STSAE_ROOT}/ckpt"
export STSAE_LOGS="${STSAE_ROOT}/logs"
export STSAE_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# PURGE POLICY, and the one path that survives it (#54).
# /work is scratch: Unity purges files untouched for 30 days, with no warning
# and no undo. Everything above lives there, so the compact part of every run
# -- config.yaml, metrics.json, dictionary.safetensors, NOT ckpt/ -- is copied
# to STSAE_DURABLE by scripts/sync_results.sh, which pipeline.sh chains after
# the tables. Home (/home/$USER) is backed up and quota'd in GB; the three
# frozen files are a few MB per run, so they fit and the checkpoints do not.
# Point this at a project/archive filesystem instead if the group has one.
export STSAE_DURABLE="${STSAE_DURABLE:-${HOME}/stsae-durable/results}"

# Slurm-facing knobs. scripts/slurm/_ladder.sh reads these; everything there is
# `${VAR:-default}`, so overriding one for a single submit never needs an edit:
#   STSAE_PARTITION=gpu bash scripts/slurm/train_grid.sh headline
# Check these against the cluster once on day 1:
#   sinfo -o "%20P %10l %N" | sort -u            # partitions
#   sinfo -o "%20N %40f"    | sort -u            # constraint/feature names
#   sacctmgr show assoc user=$USER format=account,partition
export STSAE_ACCOUNT="${STSAE_ACCOUNT:-$STSAE_PI}"
export STSAE_PARTITION="${STSAE_PARTITION:-gpu-preempt}"
export STSAE_CONSTRAINT="${STSAE_CONSTRAINT:-a100|vram40}"
export STSAE_THROTTLE="${STSAE_THROTTLE:-8}"

mkdir -p "$STSAE_ACTS" "$STSAE_ACTS_50M" "$STSAE_RESULTS" "$STSAE_CKPT_ROOT" "$STSAE_LOGS"
chmod -R g+rwX "$STSAE_ROOT" 2>/dev/null || true   # B and C read this directly

module purge
module load cuda/12.4 2>/dev/null || module load cuda 2>/dev/null || true

# uv-managed venv, shared on /work so three people get one environment.
export UV_PROJECT_ENVIRONMENT="${STSAE_ROOT}/venv"
if [ ! -d "$UV_PROJECT_ENVIRONMENT" ]; then
  echo "[env.sh] creating shared venv at $UV_PROJECT_ENVIRONMENT"
  (cd "$STSAE_REPO" && uv sync --extra cluster --extra eval)
fi
source "${UV_PROJECT_ENVIRONMENT}/bin/activate"
export PYTHONPATH="${STSAE_REPO}/src:${PYTHONPATH}"

# Compute nodes have no outbound internet.
export WANDB_MODE=offline
export WANDB_DIR="${STSAE_ROOT}/wandb"
export HF_HOME="${STSAE_ROOT}/hf"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TOKENIZERS_PARALLELISM=false
# Stage 1's small probe fits and calibration require single-threaded BLAS.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "[env.sh] STSAE_ROOT=$STSAE_ROOT  python=$(python -V 2>&1)"
