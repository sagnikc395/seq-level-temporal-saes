#!/bin/bash
# REAL final run: reads the test split ONCE (score_test). One behavior per job (array 0-3). --no-requeue is mandatory.
# Usage: PIPE=B sbatch final.sbatch   (needs: locked freeze, clean committed tree, extracted acts, passed rehearsal)
#SBATCH --job-name=s1-final
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook037,cook040
#SBATCH --no-requeue
#SBATCH --array=0-3
#SBATCH --export=ALL
#SBATCH --output=logs/final-%A_%a.out
BEHAVIORS=(structural entities langswitch persistence)
B=${BEHAVIORS[$SLURM_ARRAY_TASK_ID]}
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"; source scripts/stage1_cook/pipe.sh
preflight_git
RID="s1-$B-$FREEZE_ID"
[ ! -e "$RUNS_ROOT/$RID/TEST_READ" ] || { echo "FATAL: TEST_READ already exists for $RID"; exit 3; }
[ "$OMP_NUM_THREADS$OPENBLAS_NUM_THREADS$MKL_NUM_THREADS" = "111" ] || { echo "FATAL: BLAS threads must be 1"; exit 3; }
T0=$(date +%s)
python -m stsae.measure.run_behavior --behavior "$B" --mode final \
  --acts-dir "$ACTS_ROOT/$RID/$B" --run-id "$RID" --freeze-file "$FREEZE_FILE" --runs-dir "$RUNS_ROOT"
echo "final_seconds=$(( $(date +%s)-T0 )) end=$(date -u +%FT%TZ)"
