#!/bin/bash
#SBATCH --job-name=steer4
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --exclude=cook033,cook034,cook037
#SBATCH --output=steer4-%j.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
export PYTHONPATH=$B/ctx15/repo/src          # main at b9d67c5 (+ the X_NORM_TOL hunk)
cd $B/steer4
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
[ ! -e steer4.json ] || { echo "steer4.json exists: refusing to overwrite"; exit 1; }
echo "start $(date +%T)"
python steer4.py --selftest
HF_HUB_OFFLINE=1 python steer4.py $RESULTS $B/steer4/steer4.json $B/steer/steer_kernel.json $B/steer3/steer3.json
echo "done $(date +%T)"
