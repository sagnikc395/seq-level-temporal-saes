#!/bin/bash
# Stage 1 smoke test, pipeline B (deduped). One job per behavior (array 0-3), 1 GPU each.
# Extract hooks 0 and 9 on the full frozen dataset, then run_behavior --mode dryrun
# (label-free; never calls score_test, so no TEST_READ is created).
# Outputs go to runs/acts_smoke_dd and runs_smoke (disposable, separate from real runs).
#SBATCH --job-name=s1-smoke
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/smoke-%A_%a.out

BEHAVIORS=(structural entities langswitch persistence)
B=${BEHAVIORS[$SLURM_ARRAY_TASK_ID]}
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
echo "host=$(hostname) behavior=$B start=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
set -e
T0=$(date +%s)
python -m stsae.measure.extract --behavior "$B" --hooks 0,9 \
  --run-id "smoke-$B-dd" --out-dir runs/acts_smoke_dd --batch-size 32 \
  --model-name "$MODEL_B_NAME" --model-revision "$MODEL_B_REV" --device cuda
T1=$(date +%s); echo "extract_seconds=$((T1-T0))"
du -sh "runs/acts_smoke_dd/smoke-$B-dd"
python -m stsae.measure.run_behavior --behavior "$B" --mode dryrun \
  --acts-dir "runs/acts_smoke_dd/smoke-$B-dd/$B" --run-id "smoke-$B-dd" --runs-dir runs_smoke
T2=$(date +%s); echo "dryrun_seconds=$((T2-T1)) total_seconds=$((T2-T0)) end=$(date -u +%FT%TZ)"
