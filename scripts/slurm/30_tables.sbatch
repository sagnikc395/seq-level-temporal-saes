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
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
stsae_activate
cd "$STSAE_REPO"
OUT="${STSAE_TABLES:-paper/tables}"
# Two readers of two different things: the run tables come from every
# results/<run_id>/metrics.json, the Stage 3 comparison from the frozen
# results/stage3/core.csv that 20_eval_core.sbatch just rewrote (#31).
python analysis/make_tables.py --results "$STSAE_RESULTS" --out "$OUT"
python analysis/make_tables.py --results "$STSAE_RESULTS" --stage 3 --out "$OUT"
python scripts/slurm/gridinfo.py --no-squeue
