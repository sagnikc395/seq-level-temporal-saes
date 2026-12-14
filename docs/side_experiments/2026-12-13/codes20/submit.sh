#!/bin/bash
# codes20/RULE.md. Two chained links per seed.
source $HOME/stsae_base/scripts/env.sh
mkdir -p $B/codes20
for s in 0 1 2; do
  dep="" ids=""
  for i in 1 2; do
    j=$(sbatch --parsable --exclude=$EXCL $dep --job-name=c20-s$s-l$i --output=$B/codes20/convK4-k20-s$s-%j.out $B/dead1m/diag_budget.sbatch $s 50 convK4-k20 \
      arm=conv model.kernel_width=4 model.n_atoms=4096 model.k=20 model.causal=true)
    dep="--dependency=afterany:$j"; ids="$ids $j"
  done
  echo "s$s:$ids"
done
