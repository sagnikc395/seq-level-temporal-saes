#!/bin/bash
#SBATCH --job-name=s1-calib
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/calib-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
mkdir -p diag && cd diag
python ../diag_src/calib.py --pipe "${PIPE:-B}" --type "$TYPE" --target-gap "$GAP" --reps "${REPS:-16}" --shard "${SHARD:-0}" --labels-per-dir "${LPD:-4}" --out "calib_${PIPE:-B}_${TYPE}_${GAP}_s${SHARD:-0}.json"
