#!/bin/bash
# revive20/RULE.md. Two chained links per run.
source $HOME/stsae_base/scripts/env.sh
mkdir -p $B/revive20
sub() { local label=$1 seeds=$2; shift 2
  for s in $seeds; do
    dep="" ids=""
    for i in 1 2; do
      j=$(sbatch --parsable --exclude=$EXCL $dep --job-name=rv-$label-s$s-l$i --output=$B/revive20/$label-s$s-%j.out $B/dead1m/diag_budget.sbatch $s 50 $label "$@" model.k=20 model.dead_after_tokens=1000000)
      dep="--dependency=afterany:$j"; ids="$ids $j"
    done
    echo "$label s$s:$ids"
  done; }
sub bt-k20-dead1m       "1 2"   arm=batchtopk model.kernel_width=1 model.n_atoms=16384
sub convK4-k20-dead1m   "0 1 2" arm=conv model.kernel_width=4 model.n_atoms=4096 model.causal=true
sub convK4nc-k20-dead1m "0 1 2" arm=conv model.kernel_width=4 model.n_atoms=4096 model.causal=false
sub convK2-k20-dead1m   "0 1 2" arm=conv model.kernel_width=2 model.n_atoms=8192 model.causal=true
