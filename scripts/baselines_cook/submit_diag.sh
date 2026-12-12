#!/bin/bash
# EXPLORATORY diagnostics (advisor a3c0f8eb): label | overrides.   Each is 2 chained links (second is a resume/no-op).
source $HOME/stsae_base/scripts/env.sh
cd $B/scripts
sub() { local label=$1; shift
  j=$(sbatch --parsable --exclude=$EXCL --job-name=diag-$label-l1 --output=$B/logs/diag-$label-l1-%j.out diag_run.sbatch $label "$@")
  sbatch --parsable --exclude=$EXCL --dependency=afterany:$j --job-name=diag-$label-l2 --output=$B/logs/diag-$label-l2-%j.out diag_run.sbatch $label "$@" >/dev/null; echo "$label $j"; }
sub convK1        arm=conv model.kernel_width=1 model.n_atoms=16384 model.k=20 model.causal=true
sub bt-M4096-k5   arm=batchtopk model.kernel_width=1 model.n_atoms=4096 model.k=5
sub bt-M16384-k5  arm=batchtopk model.kernel_width=1 model.n_atoms=16384 model.k=5
sub convK2        arm=conv model.kernel_width=2 model.n_atoms=8192 model.k=10 model.causal=true
sub bt-k10        arm=batchtopk model.kernel_width=1 model.n_atoms=16384 model.k=10
sub convK4-noncausal arm=conv model.kernel_width=4 model.n_atoms=4096 model.k=5 model.causal=false
sub convK4-lr1e-3 arm=conv model.kernel_width=4 model.n_atoms=4096 model.k=5 model.causal=true train.lr=0.001
sub bt-lr1e-3     arm=batchtopk model.kernel_width=1 model.n_atoms=16384 model.k=20 train.lr=0.001
sub convK4-shuffled arm=conv model.kernel_width=4 model.n_atoms=4096 model.k=5 model.causal=true data.shuffle_tokens=true
echo e12 $(sbatch --parsable --exclude=$EXCL diag_eval.sbatch)
