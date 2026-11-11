#!/bin/bash
# REAL extraction, hooks 0,4,9,11, one behavior per job (array 0-3), 1 GPU each. Usage: PIPE=B sbatch extract_real.sbatch
#SBATCH --job-name=s1-extract
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook037,cook040
#SBATCH --no-requeue
#SBATCH --array=0-3
#SBATCH --export=ALL
#SBATCH --output=logs/extract-%A_%a.out
BEHAVIORS=(structural entities langswitch persistence)
B=${BEHAVIORS[$SLURM_ARRAY_TASK_ID]}
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"; source scripts/stage1_cook/pipe.sh
preflight_git
RID="s1-$B-$FREEZE_ID"
[ ! -e "$ACTS_ROOT/$RID" ] || { echo "FATAL: $ACTS_ROOT/$RID exists (never overwrite)"; exit 3; }
T0=$(date +%s)
python -m stsae.measure.extract --behavior "$B" --hooks 0,4,9,11 --run-id "$RID" \
  --out-dir "$ACTS_ROOT" --batch-size 32 --model-name "$MODEL_NAME" --model-revision "$MODEL_REV" --device cuda
echo "extract_seconds=$(( $(date +%s)-T0 ))"; du -sh "$ACTS_ROOT/$RID"
