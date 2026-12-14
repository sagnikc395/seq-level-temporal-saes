#!/bin/bash
# big4/RULE.md. Three chained links per seed (a link exits at once if the run is complete).
source $HOME/stsae_base/scripts/env.sh
mkdir -p $B/big4
for s in 0 1 2; do
  dep="" ids=""
  for i in 1 2 3; do
    j=$(sbatch --parsable --exclude=$EXCL $dep --job-name=big4-s$s-l$i --output=$B/big4/convK4-M16384-s$s-%j.out $B/dead1m/diag_budget.sbatch $s 50 convK4-M16384-k20-dead1m \
      arm=conv model.kernel_width=4 model.n_atoms=16384 model.k=20 model.causal=true model.dead_after_tokens=1000000)
    dep="--dependency=afterany:$j"; ids="$ids $j"
  done
  echo "s$s:$ids"
done
