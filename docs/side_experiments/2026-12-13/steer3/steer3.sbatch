#!/bin/bash
#SBATCH --job-name=steer3
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --exclude=cook033,cook034,cook037
#SBATCH --output=steer3-%j.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
export PYTHONPATH=$B/ctx15/repo/src          # main at b9d67c5 (+ the X_NORM_TOL hunk)
cd $B/steer3
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
[ ! -e steer3.json ] || { echo "steer3.json exists: refusing to overwrite"; exit 1; }
echo "start $(date +%T)"
python steer3.py --selftest
HF_HUB_OFFLINE=1 python steer3.py $RESULTS $B/steer3/steer3.json $B/steer/steer_kernel.json
echo "done $(date +%T)"
