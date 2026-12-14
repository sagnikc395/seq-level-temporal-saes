#!/bin/bash
#SBATCH --job-name=probe20
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --exclude=cook033,cook034,cook037
#SBATCH --output=probe20-%j.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
export PYTHONPATH=$B/ctx15/repo/src
cd $B/probe20
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
OUT=${OUT:-probe20.json}
[ ! -e $OUT ] || { echo "$OUT exists: refusing to overwrite"; exit 1; }
[ -n "$DRY" ] || [ -f $RESULTS/bt16k-diag-convK4-k20-shuffled-dead1m-s0-b50M-nd/metrics.json ] || { echo "shuffled control not finished"; exit 1; }
echo "start $(date +%T)"
HF_HUB_OFFLINE=1 python probe20.py $HOME/stsae_stage1/data/behaviors/structural_v1.jsonl $RESULTS $B/probe20/$OUT $DRY
echo "done $(date +%T)"
