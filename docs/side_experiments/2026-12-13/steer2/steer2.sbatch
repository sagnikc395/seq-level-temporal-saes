#!/bin/bash
#SBATCH --job-name=steer2
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:55:00
#SBATCH --exclude=cook033,cook034,cook037
#SBATCH --output=steer2-%j.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
export PYTHONPATH=$B/ctx15/repo/src          # main at b9d67c5 (+ the X_NORM_TOL hunk)
cd $B/steer2
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
[ ! -e steer2.json ] || { echo "steer2.json exists: refusing to overwrite"; exit 1; }
echo "start $(date +%T)"
[ -s $B/steer/steer_kernel.json ] || { echo "first test output missing"; exit 1; }
HF_HUB_OFFLINE=1 python steer2.py $RESULTS $B/steer/steer_kernel.json $B/steer2/steer2.json
echo "done $(date +%T)"
