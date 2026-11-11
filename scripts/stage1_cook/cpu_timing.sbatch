#!/bin/bash
# Timing test: rerun the persistence dry run (already-extracted smoke acts) with many CPUs.
# Compare with dryrun_seconds=1240 at 4 CPUs. Label-free; no score_test.
# Usage: sbatch --cpus-per-task=32 --partition=gtx --gres=gpu:1 --exclude=cook033,cook037,cook040 cpu_timing.sbatch
#SBATCH --job-name=s1-cputime
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/cputime-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK OMP=$OMP_NUM_THREADS"
T0=$(date +%s)
python -m stsae.measure.run_behavior --behavior persistence --mode dryrun \
  --acts-dir runs/acts_smoke_dd/smoke-persistence-dd/persistence --run-id "cputime-$SLURM_JOB_ID" --runs-dir runs_smoke2
echo "dryrun_seconds=$(( $(date +%s)-T0 )) cpus=$SLURM_CPUS_PER_TASK"
