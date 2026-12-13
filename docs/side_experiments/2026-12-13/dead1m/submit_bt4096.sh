#!/bin/bash
# dead1m/RULE_bt4096.md. Two chained links per seed.
source $HOME/stsae_base/scripts/env.sh
for s in 0 1 2; do
  dep="" ids=""
  for i in 1 2; do
    j=$(sbatch --parsable --exclude=$EXCL $dep --job-name=r11-bt4096-s$s-l$i --output=$B/r10/bt-M4096-k5-dead1m-s$s-%j.out $B/dead1m/diag_budget.sbatch $s 50 bt-M4096-k5-dead1m \
      arm=batchtopk model.kernel_width=1 model.n_atoms=4096 model.k=5 model.dead_after_tokens=1000000)
    dep="--dependency=afterany:$j"; ids="$ids $j"
  done
  echo "s$s:$ids"
done
