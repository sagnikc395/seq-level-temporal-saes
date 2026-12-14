#!/bin/bash
# lowk/RULE.md. Two chained links per run.
source $HOME/stsae_base/scripts/env.sh
mkdir -p $B/lowk
sub() { local label=$1; shift
  for s in 0 1 2; do
    dep="" ids=""
    for i in 1 2; do
      j=$(sbatch --parsable --exclude=$EXCL $dep --job-name=lk-$label-s$s-l$i --output=$B/lowk/$label-s$s-%j.out $B/dead1m/diag_budget.sbatch $s 50 $label "$@" model.dead_after_tokens=1000000)
      dep="--dependency=afterany:$j"; ids="$ids $j"
    done
    echo "$label s$s:$ids"
  done; }
sub bt-k5-dead1m      arm=batchtopk model.kernel_width=1 model.n_atoms=16384 model.k=5
sub bt-k10-dead1m     arm=batchtopk model.kernel_width=1 model.n_atoms=16384 model.k=10
sub convK4-k10-dead1m arm=conv model.kernel_width=4 model.n_atoms=4096 model.k=10 model.causal=true
