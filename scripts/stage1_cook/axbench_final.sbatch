#!/bin/bash
# AxBench control (#10): the ONE test read, then the pre-registered scoring. --no-requeue is mandatory.
#SBATCH --job-name=s1-axfinal
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook034,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/axfinal-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
cd "$HOME/stsae_axbench"; export PYTHONPATH="$HOME/stsae_axbench/src"
RID="s1-axbench-v3_20261130"
[ ! -e "runs/$RID/TEST_READ" ] || { echo "FATAL: TEST_READ exists for $RID"; exit 3; }
[ "$OMP_NUM_THREADS$OPENBLAS_NUM_THREADS$MKL_NUM_THREADS" = "111" ] || { echo "FATAL: BLAS threads must be 1"; exit 3; }
echo "git_head=$(git rev-parse HEAD) scoring_commit; start=$(date -u +%FT%TZ)"
python -m stsae.measure.run_behavior --behavior axbench --mode final --acts-dir "runs/acts/$RID/axbench" \
  --run-id "$RID" --freeze-file configs/stage1/FREEZE.axbench.yaml --runs-dir runs
python -m stsae.measure.control_arm --run-id "$RID" --runs-dir runs --B 10000 --seed 20261111 --out-run-id s1-axbench-gap-v3_20261130
echo "final done $(date -u +%FT%TZ)"
