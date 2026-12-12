#!/bin/bash
# usage: submit_cfg.sh CFG PREREQ_DEP      e.g. submit_cfg.sh nd-conv afterok:10123
# Submits the whole tree for one config.  Every link carries kill-on-invalid-dep and, for stages after the gate, the gate itself,
# so a failed gate cancels everything behind it instead of letting afterany links run.
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
cd $B/scripts
CFG=$1; PRE=$2
case $CFG in nd-conv) NAME=conv4; SUF=nd;; dd-bt) NAME=batchtopk; SUF=dd;; dd-conv) NAME=conv4; SUF=dd;; esac
chain() { # BUD SEED NLINKS DEP -> last job id
  local bud=$1 seed=$2 n=$3 dep=$4 prev="" j d i
  for i in $(seq 1 $n); do
    d="$dep"; [ -n "$prev" ] && d="${d:+$d,}afterany:$prev"
    local args=(--parsable --exclude=$EXCL --kill-on-invalid-dep=yes --job-name=$CFG-s$seed-b${bud}-l$i --output=$B/logs/train-$CFG-s$seed-b${bud}M-link$i-%j.out)
    [ -n "$d" ] && args+=(--dependency=$d)
    j=$(sbatch "${args[@]}" train_link.sbatch $CFG $bud $seed); prev=$j
  done
  echo $prev
}
L50=$(chain 50 0 2 "$PRE")
G=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$L50 --job-name=$CFG-gate --output=$B/logs/gate-$CFG-%j.out gate.sbatch $CFG bt16k-$NAME-s0-b50M-$SUF)
echo "$CFG seed0 b50 last=$L50 gate=$G"
D="afterok:$G"
echo "$CFG s0 b150 last=$(chain 150 0 3 "$D")"
echo "$CFG s0 b500 last=$(chain 500 0 6 "$D")"
for S in 1 2; do
  echo "$CFG s$S b50 last=$(chain 50 $S 2 "$D")"
  echo "$CFG s$S b150 last=$(chain 150 $S 3 "$D")"
  echo "$CFG s$S b500 last=$(chain 500 $S 6 "$D")"
done
echo "$CFG gate=$G" >> $B/status/submitted_trees.txt
