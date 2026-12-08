#!/bin/bash
# Fit and select on the FRESH workshop sample (fit/select splits only; never scores test). Narrow config: tau 0..3, K = 4, no samedoc. Run from ~/stsae_stage1.
#SBATCH --job-name=s1-wsfit
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook034,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/wsfit-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
R=runs/workshop/rep01
echo "host=$(hostname) data_sha=$(sha256sum $R/data/structural_v1.jsonl | cut -c1-16)"
python scripts/stage1_cook/workshop_fit.py --behavior structural --data-file $R/data/structural_v1.jsonl --acts-dir $R/acts/workshop-b/structural \
  --hook 9 --seed 42 --tau-max 3 --k 4
