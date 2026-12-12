#!/bin/bash
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:55:00
#SBATCH --requeue
#SBATCH --open-mode=append
# usage: sbatch --job-name=.. --output=.. train_link.sbatch CFG BUDGET_M SEED     CFG in nd-conv | dd-bt | dd-conv
exec bash $HOME/stsae_base/scripts/train_link_body.sh "$@"
