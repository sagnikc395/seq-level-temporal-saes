#!/bin/bash
# Stage the pinned Stage 2 judge from the network-enabled CPU partition.
# Submit from a Unity login node:
#   mkdir -p logs/stage2
#   sbatch scripts/slurm/stage_judge.sbatch
# Compute jobs then load it from $HF_HOME with local_files_only=True.
#
# See docs/stage2_judge.md for the model choice and the later generation/score split.
#SBATCH --job-name=stsae-stage-judge
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/stage2/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
stsae_activate
cd "$STSAE_REPO"
python -m stsae.steer.judge --cache-dir "$HF_HOME"
