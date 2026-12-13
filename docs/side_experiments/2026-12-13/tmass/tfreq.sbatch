#!/bin/bash
#SBATCH --job-name=tfreq
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --exclude=cook033,cook034,cook037
#SBATCH --output=tfreq-%j.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
export PYTHONPATH=$B/repo/src
cd $B/tmass
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
[ ! -e tfreq.json ] || { echo "tfreq.json exists: refusing to overwrite"; exit 1; }
runs=""
for s in 0 1 2; do runs="$runs bt16k-conv4-s$s-b50M-nd bt16k-diag-convK4-dead1m-s$s-b50M-nd bt16k-diag-convK4-k20-s$s-b50M-nd"; done
python posthoc_freq.py tfreq.json $runs bt16k-diag-convK4-noncausal-s0-b50M-nd
