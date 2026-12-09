#!/usr/bin/env bash
# Shared Unity paths for the batch scripts and grid launchers.
export STSAE_PI="${STSAE_PI:-${SLURM_JOB_ACCOUNT:-}}"
if [[ -z "${STSAE_ROOT:-}" ]]; then
  if [[ -z "$STSAE_PI" || "$STSAE_PI" == pi_CHANGEME ]]; then
    echo "Set STSAE_ROOT to shared scratch or supply the Unity PI account." >&2
    return 2
  fi
  export STSAE_ROOT="/work/${STSAE_PI}/stsae"
fi

export STSAE_ACTS_ROOT="${STSAE_ROOT}/acts"
export STSAE_ACTS="${STSAE_ACTS_ROOT}/pythia160m-L8-150M"       # Stage 3 grid (#30)
export STSAE_ACTS_50M="${STSAE_ACTS_ROOT}/pythia160m-L8-50M"    # Stage 1 epiplexity go/no-go (#16)
export STSAE_RESULTS="${STSAE_RESULTS:-${STSAE_ROOT}/results}"
# Second model (#34, stretch). Its own cache and its OWN results root: one
# results/ per model, because results/stage3/core.csv has no model column and a
# mixed root would pair a Gemma run against a Pythia one in the contrast table.
export STSAE_ACTS_GEMMA="${STSAE_ACTS_ROOT}/gemma2-2b-L12-37M"
export STSAE_RESULTS_GEMMA="${STSAE_ROOT}/results-gemma"
export STSAE_CKPT_ROOT="${STSAE_ROOT}/ckpt"
export STSAE_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# PURGE POLICY, and the one path that survives it (#54).
# /work is scratch: Unity purges files untouched for 30 days, with no warning
# and no undo. Everything above lives there, so the compact part of every run
# -- config.yaml, metrics.json, dictionary.safetensors, NOT ckpt/ -- is copied
# to STSAE_DURABLE by scripts/sync_results.sh, which pipeline.sh chains after
# the tables. Home (/home/$USER) is backed up and quota'd in GB; the three
# frozen files are a few MB per run, so they fit and the checkpoints do not.
# Point this at a project/archive filesystem instead if the group has one.
export STSAE_DURABLE="${STSAE_DURABLE:-${HOME}/stsae-durable/results}"

export STSAE_LOGS="${STSAE_LOGS:-${STSAE_ROOT}/logs}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${STSAE_ROOT}/venv}"

stsae_cuda() {
  module purge 2>/dev/null || true
  module load cuda/12.4 2>/dev/null || module load cuda 2>/dev/null || true
}

stsae_activate() {
  if [[ ! -r "$UV_PROJECT_ENVIRONMENT/bin/activate" ]]; then
    echo "Shared venv missing at $UV_PROJECT_ENVIRONMENT. Submit scripts/slurm/uv_sync.sbatch first." >&2
    return 2
  fi
  source "$UV_PROJECT_ENVIRONMENT/bin/activate" || return
  export PYTHONPATH="$STSAE_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
}

# Compute nodes have no outbound internet.
export WANDB_MODE=offline
export WANDB_DIR="${WANDB_DIR:-${STSAE_ROOT}/wandb}"
export HF_HOME="${HF_HOME:-${STSAE_ROOT}/hf}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TOKENIZERS_PARALLELISM=false
# Stage 1's small probe fits and calibration require single-threaded BLAS.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
