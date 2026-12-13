#!/bin/bash
# BatchTopK k=5 revival control (dead1m/RULE_bt5.md) and the kernel-width figure (ksweep/RULE.md). Two chained links each.
source $HOME/stsae_base/scripts/env.sh
mkdir -p $B/r10 && cd $B/r10
sub() { local seed=$1 label=$2; shift 2
  local dep="" ids=""
  for i in 1 2; do
    j=$(sbatch --parsable --exclude=$EXCL $dep --job-name=r10-$label-s$seed-l$i --output=$B/r10/$label-s$seed-%j.out $B/dead1m/diag_budget.sbatch $seed 50 $label "$@")
    dep="--dependency=afterany:$j"; ids="$ids $j"
  done
  echo "$label s$seed:$ids"; }
BT5="arm=batchtopk model.kernel_width=1 model.n_atoms=16384 model.k=5"
for s in 0 1 2; do
  sub $s bt-M16384-k5-dead4m $BT5 model.dead_after_tokens=4000000
done
CONV="arm=conv model.causal=true"
for s in 1 2; do sub $s convK2 $CONV model.kernel_width=2 model.n_atoms=8192 model.k=10; done
for s in 0 1 2; do sub $s convK8 $CONV model.kernel_width=8 model.n_atoms=2048 model.k=2.5; done
