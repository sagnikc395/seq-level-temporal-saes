#!/bin/bash
#SBATCH --job-name=s1-dirsim2
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook037,cook040
#SBATCH --export=ALL
#SBATCH --output=logs/dirsim2-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
mkdir -p diag && cd diag
python ../diag_src/dir_sim2.py --pipe "$PIPE"
