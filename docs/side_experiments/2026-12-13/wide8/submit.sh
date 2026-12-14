#!/bin/bash
# wide8/RULE.md. Two chained links per run.
source $HOME/stsae_base/scripts/env.sh
mkdir -p $B/wide8
sub() { local label=$1; shift
  for s in 0 1 2; do
    dep="" ids=""
    for i in 1 2; do
      j=$(sbatch --parsable --exclude=$EXCL $dep --job-name=w8-$label-s$s-l$i --output=$B/wide8/$label-s$s-%j.out $B/dead1m/diag_budget.sbatch $s 50 $label "$@" model.dead_after_tokens=1000000)
      dep="--dependency=afterany:$j"; ids="$ids $j"
    done
    echo "$label s$s:$ids"
  done; }
sub convK8-k20-dead1m arm=conv model.kernel_width=8 model.n_atoms=2048 model.k=20 model.causal=true
sub bt-k40-dead1m     arm=batchtopk model.kernel_width=1 model.n_atoms=16384 model.k=40
sub convK4-k40-dead1m arm=conv model.kernel_width=4 model.n_atoms=4096 model.k=40 model.causal=true
