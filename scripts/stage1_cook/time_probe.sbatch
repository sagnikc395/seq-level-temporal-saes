#!/bin/bash
# Step 0 timing of single and window probes with 1 BLAS thread. FIT split only; prints no AUROC.
#SBATCH --job-name=s1-tprobe
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook037,cook040
#SBATCH --output=logs/tprobe-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host=$(hostname) $(lscpu | grep 'Model name' | sed 's/  */ /g')"
python scripts/stage1_cook/time_probe.py --behavior "${BEHAVIOR:-structural}" \
  --acts-dir "runs/acts_smoke_dd/smoke-${BEHAVIOR:-structural}-dd/${BEHAVIOR:-structural}" --hook 9 --ks 2,8
