#!/bin/bash
#SBATCH --job-name=b-eval-core
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%A_%a.out
# Core metrics + motif taxonomy for every finished run. Short; interleaves
# fine around A's long training array (PLAN.md 4.3).
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env.sh"
cd "$STSAE_REPO"

python -m stsae.evaluate \
  --results "$STSAE_RESULTS" \
  --acts "$STSAE_ACTS" \
  --model EleutherAI/pythia-160m \
  --layer 8 \
  --n-batches 64 \
  ${STSAE_RUNS:+--runs $STSAE_RUNS}
