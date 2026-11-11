#!/bin/bash
# Rehearsal of the final sweeps (no score_test). One behavior per job. Usage: PIPE=B sbatch --array=0-3 rehearsal.sbatch
# Go gate (logged before running): worst behavior <= 60 min (half the 2 h cap).
#SBATCH --job-name=s1-rehearse
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/rehearse-%A_%a.out
BEHAVIORS=(structural entities langswitch persistence)
B=${BEHAVIORS[$SLURM_ARRAY_TASK_ID]}
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"; source scripts/stage1_cook/pipe.sh
echo "host=$(hostname) $(lscpu | grep 'Model name' | sed 's/  */ /g')"
python scripts/stage1_cook/rehearsal.py --behavior "$B" --acts-dir "$ACTS_ROOT/s1-$B-$FREEZE_ID/$B" --hooks "${HOOKS:-9,0,4,11}"
