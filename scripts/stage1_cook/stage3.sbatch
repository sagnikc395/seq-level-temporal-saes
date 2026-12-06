#!/bin/bash
#SBATCH --job-name=stage3
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:55:00
#SBATCH --exclude=cook033,cook034,cook037,cook040
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
# Submit with run_stage3.sh from the COOK login node.
set -eo pipefail
. /etc/profile
module purge
module load llm-r580/2026.09
set -u
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD/src"
export STSAE_SRC="$PWD/src"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
: "${STSAE_ACTS:?set the full Stage 3 cache path}"
: "${PILE_REVISION:?set the commit SHA of the staged Pile snapshot}"

case "${1:-}" in
  cache)
    : "${TEXT:?set the path to the staged Pile train JSONL}"
    mkdir -p "$STSAE_ACTS"
    flock -n "$STSAE_ACTS/.stage3.lock" python -u scripts/stage1_cook/cache_acts_jsonl.py \
      --text "$TEXT" --out "$STSAE_ACTS" --tokens 150000000 \
      --stage3-dataset-revision "$PILE_REVISION"
    ;;
  smoke)
    : "${STSAE_RESULTS:?set the Stage 3 results path}"
    [[ -d "$STSAE_ACTS" ]] || { echo "Missing cache: $STSAE_ACTS" >&2; exit 1; }
    flock -n "$STSAE_ACTS/.stage3.lock" python -u scripts/stage1_cook/stage3_smoke.py \
      "$STSAE_ACTS" "$PILE_REVISION" "$STSAE_RESULTS/smoke/$SLURM_JOB_ID"
    ;;
  *) echo "Usage: sbatch scripts/stage1_cook/stage3.sbatch {cache|smoke}" >&2; exit 2 ;;
esac
