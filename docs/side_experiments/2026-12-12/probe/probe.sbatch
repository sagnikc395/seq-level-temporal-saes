#!/bin/bash
#SBATCH --job-name=probe
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --exclude=cook033,cook034,cook037
#SBATCH --output=probe-%j.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
export PYTHONPATH=$B/ctx15/repo/src          # main at b9d67c5 (+ the X_NORM_TOL hunk)
cd $B/probe
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
echo "start $(date +%T)"
HF_HUB_OFFLINE=1 python probe_conv.py $HOME/stsae_stage1/data/behaviors/structural_v1.jsonl $RESULTS $B/probe/probe_structural.json
echo "done $(date +%T)"
