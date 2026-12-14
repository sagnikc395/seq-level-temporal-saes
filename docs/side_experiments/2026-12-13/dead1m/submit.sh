#!/bin/bash
# Three runs; each is a chain of links that resume (a link exits at once if the run is complete).
source $HOME/stsae_base/scripts/env.sh
cd $B/dead1m
sub() { local links=$1 seed=$2 bud=$3 label=$4; shift 4
  local dep="" ids=""
  for i in $(seq $links); do
    j=$(sbatch --parsable --exclude=$EXCL $dep --job-name=d1m-$label-b$bud-l$i --output=$B/dead1m/$label-s$seed-b${bud}M-%j.out diag_budget.sbatch $seed $bud $label "$@")
    dep="--dependency=afterany:$j"; ids="$ids $j"
  done
  echo "$label s$seed ${bud}M:$ids"; }
BT="arm=batchtopk model.kernel_width=1 model.n_atoms=16384 model.k=20 model.dead_after_tokens=1000000"
CONV="arm=conv model.kernel_width=4 model.n_atoms=4096 model.k=5 model.causal=true model.dead_after_tokens=1000000"
sub 2 0 50  bt-k20-dead1m $BT
sub 4 0 500 convK4-dead1m $CONV
sub 4 0 500 bt-k20-dead1m $BT
