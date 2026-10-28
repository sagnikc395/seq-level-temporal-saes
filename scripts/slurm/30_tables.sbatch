#!/bin/bash
#SBATCH --job-name=stsae-tables
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/eval/%x-%j.out
#
# results/ -> LaTeX. The tail of the dependency chain; also fine by hand.
#   mkdir -p logs/eval && sbatch scripts/slurm/30_tables.sbatch
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env.sh"
cd "$STSAE_REPO"
python analysis/make_tables.py --results "$STSAE_RESULTS" --out "${STSAE_TABLES:-paper/tables}"
python scripts/slurm/gridinfo.py --no-squeue
