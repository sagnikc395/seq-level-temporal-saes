#!/bin/bash
# usage: submit_seeds.sh CFG GATE_JOBID   -> seeds 1,2 at 50/150/500M behind the config's seed-0 gate
source $HOME/stsae_base/scripts/env.sh
cd $B/scripts
CFG=$1; G=$2; D="afterok:$G"
chain() {
  local bud=$1 seed=$2 n=$3 dep=$4 prev="" j d i
  for i in $(seq 1 $n); do
    d="$dep"; [ -n "$prev" ] && d="${d:+$d,}afterany:$prev"
    local args=(--parsable --exclude=$EXCL --kill-on-invalid-dep=yes --job-name=$CFG-s$seed-b${bud}-l$i --output=$B/logs/train-$CFG-s$seed-b${bud}M-link$i-%j.out)
    [ -n "$d" ] && args+=(--dependency=$d)
    j=$(sbatch "${args[@]}" train_link.sbatch $CFG $bud $seed); prev=$j
  done
  echo $prev
}
for S in 1 2; do
  a=$(chain 50 $S 2 "$D"); b=$(chain 150 $S 3 "$D"); c=$(chain 500 $S 6 "$D")
  echo "$CFG s$S last links: 50=$a 150=$b 500=$c"
done
