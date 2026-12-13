#!/bin/bash
source $HOME/stsae_base/scripts/env.sh
cd $B/dead1m
CONV="arm=conv model.kernel_width=4 model.n_atoms=4096 model.k=5 model.causal=true model.dead_after_tokens=1000000"
for s in 1 2; do
  j=$(sbatch --parsable --exclude=$EXCL --job-name=d1m-conv-s$s-b50-l1 --output=$B/dead1m/convK4-dead1m-s$s-b50M-%j.out diag_budget.sbatch $s 50 convK4-dead1m $CONV)
  k=$(sbatch --parsable --exclude=$EXCL --dependency=afterany:$j --job-name=d1m-conv-s$s-b50-l2 --output=$B/dead1m/convK4-dead1m-s$s-b50M-%j.out diag_budget.sbatch $s 50 convK4-dead1m $CONV)
  echo "convK4-dead1m s$s 50M: $j $k"
done
