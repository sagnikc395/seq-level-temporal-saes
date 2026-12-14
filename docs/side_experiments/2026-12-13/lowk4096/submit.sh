#!/bin/bash
# lowk4096/RULE.md. Two chained links per run, as lowk/submit.sh.
source $HOME/stsae_base/scripts/env.sh
mkdir -p $B/lowk4096
label=bt4096-k5-dead1m
for s in 0 1 2; do
  dep="" ids=""
  for i in 1 2; do
    j=$(sbatch --parsable --exclude=$EXCL $dep --job-name=lk4-s$s-l$i --output=$B/lowk4096/$label-s$s-%j.out $B/dead1m/diag_budget.sbatch $s 50 $label arm=batchtopk model.kernel_width=1 model.n_atoms=4096 model.k=5 model.dead_after_tokens=1000000)
    dep="--dependency=afterany:$j"; ids="$ids $j"
  done
  echo "$label s$s:$ids"
done
