#!/bin/bash
# THE single test read for the fresh workshop sample. Run from ~/stsae_stage1 with CONFIRM_TEST_READ set to the data sha256 prefix. One run id, one read.
#SBATCH --job-name=s1-wsscore
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook034,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/wsscore-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
R=runs/workshop/rep01
echo "host=$(hostname)"
python scripts/stage1_cook/workshop_score.py --data-file $R/data/structural_v1.jsonl --acts-dir $R/acts/workshop-b/structural \
  --run-id workshop-structural-fresh-v1 --freeze-note docs/workshop_analysis_freeze.md
