#!/bin/bash
#SBATCH --job-name=stsae-run
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|vram40
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/misc/%x-%j.out
#
# Generic runner: everything after the script name is passed to python.
#
#   mkdir -p logs/misc
#   sbatch scripts/slurm/run.sbatch -m stsae.evaluate --results "$STSAE_RESULTS" --acts "$STSAE_ACTS"
#   sbatch --partition=cpu --gres=NONE scripts/slurm/run.sbatch analysis/make_tables.py --results ...
#
# For anything run more than twice, write a named sbatch file instead: the
# point of a wrapper is that the command is recorded, not retyped.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
stsae_cuda
stsae_activate
cd "$STSAE_REPO"
echo "node=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} cmd=python $*"
srun python "$@"
