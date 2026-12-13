#!/bin/bash
source $HOME/stsae_base/scripts/env.sh
mkdir -p $B/order20
dep="" ids=""
for i in 1 2; do
  j=$(sbatch --parsable --exclude=$EXCL $dep --job-name=o20-s0-l$i --output=$B/order20/shuf-s0-%j.out $B/dead1m/diag_budget.sbatch 0 50 convK4-k20-shuffled-dead1m \
    arm=conv model.kernel_width=4 model.n_atoms=4096 model.k=20 model.causal=true model.dead_after_tokens=1000000 data.shuffle_tokens=true)
  dep="--dependency=afterany:$j"; ids="$ids $j"
done
echo "$ids"
