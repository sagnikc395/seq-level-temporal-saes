#!/bin/bash
#SBATCH --job-name=s1-lc
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/lc-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
mkdir -p diag && cd diag
python ../diag_src/calib.py --pipe B --type "$TYPE" --target-gap "$GAP" --reps "${REPS:-16}" --shard "$SHARD" --labels-per-dir 4 --n-fit "$NFIT" --out "lc_${TYPE}_${GAP}_n${NFIT}_s${SHARD}.json"
