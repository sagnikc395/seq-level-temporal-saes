#!/bin/bash
#SBATCH --job-name=bt-cache
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=05:30:00
#SBATCH --output=/nfs/cook-home/dparpani/stsae_base/logs/cache-%A_%a.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
cd $B/repo
python -m stsae.cache_acts --layer 9 --tokens 525000000 --out $ACTS \
  --n-tasks 16 --task-id $SLURM_ARRAY_TASK_ID \
  --model-revision $MODEL_REV --dataset-revision $DS_REV
