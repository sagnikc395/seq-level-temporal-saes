#!/bin/bash
#SBATCH --job-name=headroom
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --exclude=cook033,cook034,cook037
#SBATCH --output=headroom-%j.out
# usage: sbatch --export=ALL,TAG=dd,RUN=bt16k-batchtopk-s0-b500M-dd,OUT=timing_s0,ARGS="--n-fit 2 --n-select 1 --n-test 1" headroom.sbatch
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
[ "$TAG" = "dd" ] && source $HOME/stsae_base/scripts/env_dd.sh
cd $B/repo
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
mkdir -p $B/headroom
python $B/headroom/headroom_run.py $RESULTS $ACTS $RUN $B/headroom/$OUT.json $ARGS
