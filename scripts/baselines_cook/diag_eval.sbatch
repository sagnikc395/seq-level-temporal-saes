#!/bin/bash
#SBATCH --job-name=diag-e12
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/cook-home/dparpani/stsae_base/logs/diag-e12-%j.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
cd $B/repo
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
python $B/scripts/diag_eval.py $RESULTS $ACTS bt16k-conv4-s0-b50M-nd $B/diag/e12_conv4-s0-b50M-nd.json
