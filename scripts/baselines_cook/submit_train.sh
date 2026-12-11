#!/bin/bash
# Resubmit smoke + all training (cache and gates are done).  Login-node safe.
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
cd $B/scripts
X="--exclude=$EXCL"
for BUD in 50 150; do for ARM in batchtopk tsae; do for S in 0 1 2; do
  L=$ARM-s$S-b${BUD}M
  J=$(sbatch --parsable $X --job-name=bt-$L --output=$B/logs/train-$L-%j.out train_run.sbatch $ARM $S $BUD)
  echo "$L $J"
done; done; done
for ARM in batchtopk tsae; do for S in 0 1 2; do
  L=$ARM-s$S-b500M; PREV=""
  for LINK in 1 2 3 4 5; do
    if [ -z "$PREV" ]; then D=""; else D="--dependency=afterany:$PREV"; fi
    PREV=$(sbatch --parsable $X $D --job-name=bt-$L --output=$B/logs/train-$L-link$LINK-%j.out train_run.sbatch $ARM $S 500)
  done
  echo "$L last-link=$PREV"
done; done
