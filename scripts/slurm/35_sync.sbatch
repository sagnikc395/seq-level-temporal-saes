#!/bin/bash
#SBATCH --job-name=stsae-sync
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=logs/eval/%x-%j.out
# Thin wrapper over scripts/sync_results.sh (#54): copy the three frozen files
# of every run off scratch once the tables are built. mkdir -p logs/eval before
# submitting directly -- slurm needs the -o directory to exist.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-${STSAE_REPO:?Submit this job from the repository root}}"
if [[ -z "${STSAE_RESULTS:-}" || -z "${STSAE_DURABLE:-}" ]]; then
  source scripts/slurm/_setup.sh
fi
exec bash scripts/sync_results.sh
