#!/bin/bash
# Fresh-sample extraction, hooks 0 and 9, deduped Pythia, 1 GPU. Run from ~/stsae_stage1.
#SBATCH --job-name=s1-wsextract
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/wsextract-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
R=runs/workshop/rep01
python scripts/stage1_cook/workshop_extract.py --data-file $R/data/structural_v1.jsonl --out-dir $R/acts --run-id workshop-b
du -sh $R/acts/workshop-b
