#!/bin/bash
# Parity check for workshop_fit.py on ARCHIVED data. Usage: SEED=42 sbatch workshop_parity.sbatch   (42 must equal job 3799's digest; 43 must differ)
#SBATCH --job-name=s1-parity
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/parity-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"; source scripts/stage1_cook/pipe.sh
echo "host=$(hostname) seed=${SEED:-42}"
python scripts/stage1_cook/workshop_fit.py --behavior structural --data-file data/behaviors/structural_v1.jsonl \
  --acts-dir "$ACTS_ROOT/s1-structural-$FREEZE_ID/structural" --hook 9 --seed "${SEED:-42}" --tau-max 7 --k 2,4,6,8 --samedoc
