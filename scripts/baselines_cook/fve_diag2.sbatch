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
A8=$HOME/stsae_epi/acts50M
python fve_diag2.py $RESULTS 96 bt16k-batchtopk-s1-b500M@$ACTS bt16k-tsae-s2-b500M@$ACTS bt16k-batchtopk-s0-b150M@$ACTS bt16k-batchtopk-s0-b50M@$ACTS bt16k-batchtopk-s0-b50M-hs8@$A8
