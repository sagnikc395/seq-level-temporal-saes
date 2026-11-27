#!/bin/bash
# Build one calibration cache (#16 amendment C1/C2) on a compute node. No GPU needed.
# Env: KIND (gauss|planted), OUT, SRC (real cache, planted only), LAM (planted only), SEED.
#SBATCH --job-name=calibcache
#SBATCH --partition=gtx
#SBATCH --gres=gpu:0
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --exclude=cook033,cook034,cook037,cook040
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
set +u
. /etc/profile
module purge
module load llm-r580/2026.09
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONPATH="${STSAE_SRC:-$SLURM_SUBMIT_DIR/repo/src}"
python scripts/stage1_cook/make_calib_cache.py --kind "${KIND}" --out "${OUT}" --seed "${SEED:-0}" ${SRC:+--src "${SRC}"} ${LAM:+--lam "${LAM}"}
