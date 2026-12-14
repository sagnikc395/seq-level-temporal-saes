#!/bin/bash
# Score the saved Stage 2 completions and rebuild arms.csv on one >=23 GB GPU.
# Prepare the environment and judge weights first; see docs/stage2_judge.md.
#
#   mkdir -p logs/stage2
#   bash scripts/slurm/preflight_judge.sh
#   sbatch scripts/slurm/score_stage2_judge.sbatch
#
# Paths and batch size can be overridden with STSAE_STAGE2_RECORDS,
# STSAE_STAGE2_MANIFEST, STSAE_STAGE2_COMPLETIONS, STSAE_STAGE2_OUTPUT,
# STSAE_STAGE2_SEEDS, and STSAE_STAGE2_JUDGE_BATCH_SIZE.
# Re-submit after interruption; successful scores are reused from judge-cache.sqlite.
#
# vLLM/PyTorch CUDA libraries are installed in the shared venv. Do not load the
# system CUDA 12.4 toolkit over the CUDA 13 vLLM wheel.
#SBATCH --job-name=stsae-stage2-judge
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# A 3B judge in bf16 needs ~8 GB of weights plus the KV cache; any >=23 GB card
# is enough. Do NOT narrow this to a100|vram40: on the non-preempt gpu
# partition that combination matches no node here and sbatch rejects the job
# outright ("Requested node configuration is not available").
#SBATCH --constraint=vram23
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/stage2/%x-%j.out
#SBATCH --export=ALL
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
module purge 2>/dev/null || true
stsae_activate
cd "$STSAE_REPO"

RECORDS=${STSAE_STAGE2_RECORDS:-"$STSAE_REPO/data/behaviors/multitoken_entity_v2.jsonl"}
MANIFEST=${STSAE_STAGE2_MANIFEST:-"$STSAE_ACTS_ROOT/stage2-entities/entities/manifest.json"}
COMPLETIONS=${STSAE_STAGE2_COMPLETIONS:-"$STSAE_RESULTS/stage2/completions"}
OUTPUT=${STSAE_STAGE2_OUTPUT:-"$STSAE_RESULTS/stage2"}
BATCH_SIZE=${STSAE_STAGE2_JUDGE_BATCH_SIZE:-64}
N_BOOTSTRAP=${STSAE_STAGE2_N_BOOTSTRAP:-10000}
IFS=, read -r -a SEEDS <<< "${STSAE_STAGE2_SEEDS:-0,1,2}"

for required_file in "$RECORDS" "$MANIFEST"; do
  if [[ ! -s "$required_file" ]]; then
    echo "Required Stage 2 input is missing or empty: $required_file" >&2
    exit 2
  fi
done
if [[ ! -d "$COMPLETIONS" ]]; then
  echo "Stage 2 completion directory does not exist: $COMPLETIONS" >&2
  exit 2
fi
if [[ ! "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "STSAE_STAGE2_JUDGE_BATCH_SIZE must be a positive integer." >&2
  exit 2
fi

# Match the scheduler's active-sequence limit to the input batch by default.
export STSAE_JUDGE_MAX_NUM_SEQS=${STSAE_JUDGE_MAX_NUM_SEQS:-$BATCH_SIZE}
export STSAE_JUDGE_GPU_MEMORY_UTILIZATION=${STSAE_JUDGE_GPU_MEMORY_UTILIZATION:-0.9}
export HF_HUB_OFFLINE=1

python - <<'PY'
import sys

import torch
import vllm
from packaging.version import Version

if Version(vllm.__version__).base_version < Version("0.34.0"):
    sys.exit(
        f"Stage 2 scoring needs vLLM >=0.34.0; found {vllm.__version__}. "
        "Run scripts/slurm/uv_sync.sbatch with --extra judge first."
    )
if not torch.cuda.is_available():
    sys.exit("No CUDA GPU is visible to this SLURM job.")
print(
    f"GPU={torch.cuda.get_device_name(0)} torch={torch.__version__} "
    f"torch_cuda={torch.version.cuda} vllm={vllm.__version__}"
)
PY

python -m stsae.steer.judge --check --cache-dir "$HF_HOME"
echo "node=$(hostname) batch_size=$BATCH_SIZE max_num_seqs=$STSAE_JUDGE_MAX_NUM_SEQS"

srun python -m stsae.steer.score_stage2 \
  --records "$RECORDS" \
  --manifest "$MANIFEST" \
  --completions "$COMPLETIONS" \
  --output "$OUTPUT" \
  --layer "${STSAE_STAGE2_LAYER:-8}" \
  --k 4 \
  --seeds "${SEEDS[@]}" \
  --batch-size "$BATCH_SIZE" \
  --n-bootstrap "$N_BOOTSTRAP" \
  --judge-cache-db "${STSAE_STAGE2_JUDGE_CACHE_DB:-$OUTPUT/judge-cache.sqlite}"
