#!/bin/bash
# Submit the whole baseline pipeline with dependencies.  Login-node safe: only calls sbatch.
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
cd $B/scripts
X="--exclude=$EXCL"
CA=$(sbatch --parsable $X --array=0-15 cache.sbatch)
CF=$(sbatch --parsable $X --dependency=afterok:$CA cache_finish.sbatch)
GT=$(sbatch --parsable $X gates.sbatch)
SM=$(sbatch --parsable $X --dependency=afterok:$CF:$GT smoke.sbatch)
echo "cache=$CA manifest=$CF gates=$GT smoke=$SM"
# 50M and 150M: one job each (fit inside the 6 h cap).
for BUD in 50 150; do for ARM in batchtopk tsae; do for S in 0 1 2; do
  L=$ARM-s$S-b${BUD}M
  J=$(sbatch --parsable $X --dependency=afterok:$SM --job-name=bt-$L --output=$B/logs/train-$L-%j.out train_run.sbatch $ARM $S $BUD)
  echo "$L $J"
done; done; done
# 500M: chain of resumable links (6 h cap per job).
for ARM in batchtopk tsae; do for S in 0 1 2; do
  L=$ARM-s$S-b500M; PREV=""
  for LINK in 1 2 3 4 5; do
    if [ -z "$PREV" ]; then D="--dependency=afterok:$SM"; else D="--dependency=afterany:$PREV"; fi
    PREV=$(sbatch --parsable $X $D --job-name=bt-$L --output=$B/logs/train-$L-link$LINK-%j.out train_run.sbatch $ARM $S 500)
  done
  echo "$L last-link=$PREV"
done; done
squeue -u $USER -o "%i %j %T %E" | head -60
