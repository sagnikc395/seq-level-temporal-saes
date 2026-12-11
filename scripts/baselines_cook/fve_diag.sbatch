#!/bin/bash
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
cd $B/scripts
python fve_diag.py $RESULTS $ACTS hs9 128 bt16k-batchtopk-s1-b500M bt16k-tsae-s2-b500M bt16k-batchtopk-s0-b50M
