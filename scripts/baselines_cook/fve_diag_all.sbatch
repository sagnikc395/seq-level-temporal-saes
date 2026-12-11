#!/bin/bash
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
cd $B/scripts
RUNS=$(for f in $B/status/*-b*M.done; do n=$(basename $f .done); case $n in *-const*|*-hs8) continue;; esac; echo bt16k-$n; done)
sed 's/fve_diag.json/fve_diag_all.json/; s/with_suffix(".json")/with_name("fve_diag_all.json")/' fve_diag.py > fve_diag_all.py
python fve_diag_all.py $RESULTS $ACTS hs9 128 $RUNS
