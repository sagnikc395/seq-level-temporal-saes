#!/bin/bash
#SBATCH --job-name=passage
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --exclude=cook033,cook034,cook037
#SBATCH --output=passage-%j.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
export PYTHONPATH=$B/ctx15/repo/src
cd $B/passage
OUT=${OUT:-passage.json}
[ ! -e $OUT ] || { echo "$OUT exists: refusing to overwrite"; exit 1; }
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
PQ=$HOME/.cache/huggingface/hub/datasets--NeelNanda--pile-10k/snapshots/127bfedcd5047750df5ccf3a12979a47bfa0bafa/data/train-00000-of-00001-4746b8785c874cc7.parquet
echo "start $(date +%T) parquet=$PQ"
HF_HUB_OFFLINE=1 python passage.py "$PQ" $RESULTS $B/passage/$OUT $DRY
echo "done $(date +%T)"
