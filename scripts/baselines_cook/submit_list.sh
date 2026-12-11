#!/bin/bash
# usage: submit_list.sh ARM:SEED:BUDGET_M ...   (500 -> chain of 5 resumable links; otherwise one job)
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
cd $B/scripts
for e in "$@"; do
  IFS=: read ARM S BUD <<< "$e"; L=$ARM-s$S-b${BUD}M
  if [ "$BUD" = 500 ]; then
    PREV=""
    for LINK in 1 2 3 4 5; do
      if [ -z "$PREV" ]; then D=""; else D="--dependency=afterany:$PREV"; fi
      PREV=$(sbatch --parsable --exclude=$EXCL $D --job-name=bt-$L --output=$B/logs/train-$L-link$LINK-%j.out train_run.sbatch $ARM $S $BUD)
    done; echo "$L chain last=$PREV"
  else
    J=$(sbatch --parsable --exclude=$EXCL --job-name=bt-$L --output=$B/logs/train-$L-%j.out train_run.sbatch $ARM $S $BUD); echo "$L $J"
  fi
done
