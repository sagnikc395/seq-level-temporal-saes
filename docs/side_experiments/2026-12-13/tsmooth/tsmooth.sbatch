#!/bin/bash
#SBATCH --job-name=tsmooth
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --exclude=cook033,cook034,cook037
#SBATCH --output=tsmooth-%j.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
export PYTHONPATH=$B/repo/src
cd $B/tsmooth
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
[ ! -e tsmooth.json ] || { echo "tsmooth.json exists: refusing to overwrite"; exit 1; }
python tsmooth.py tsmooth.json
