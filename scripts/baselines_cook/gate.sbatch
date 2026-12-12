#!/bin/bash
#SBATCH --partition=gtx
#SBATCH --gres=gpu:0
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
# usage: gate.sbatch CFG RUN.  Any exit other than PASS leaves HALT.CFG so the afterany links that follow cannot train.
source $HOME/stsae_base/scripts/env.sh
python $B/scripts/gate.py $1 $2 $RESULTS $B/status && exit 0
rc=$?; [ -f $B/status/HALT.$1 ] || echo "gate crashed or failed (rc=$rc)" > $B/status/HALT.$1
exit 1
