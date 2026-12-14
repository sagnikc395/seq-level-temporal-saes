#!/bin/bash
#SBATCH --job-name=recheck2
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --exclude=cook033,cook034,cook037
#SBATCH --output=recheck2-%j.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
export PYTHONPATH=$B/repo/src                # the copy evaluate.py ran from (env.sh); used only for the batch loader
cd $B/recheck
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
[ ! -e recheck2.json ] || { echo "recheck2.json exists: refusing to overwrite"; exit 1; }
echo "start $(date +%T)"
HF_HUB_OFFLINE=1 python recheck.py $B/recheck/recheck2.json
echo "done $(date +%T)"
