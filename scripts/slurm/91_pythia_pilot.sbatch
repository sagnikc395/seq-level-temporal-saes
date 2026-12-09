#!/bin/bash
#SBATCH --job-name=stsae-pythia-pilot
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=logs/train/%x-%j.out
# Submit from the Unity repo root with a prepared .venv and logs/train directory.
# Set either PILOT_ACTS to a verified hook-9 cache or PILOT_TEXT to staged
# Pile train JSONL and PILOT_DATASET_REVISION to its upstream commit SHA.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
PYTHON="$PWD/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Set up the repository's .venv before submitting this job (see README.md)." >&2
  exit 2
fi

if [[ -n "${PILOT_ACTS:-}" && -n "${PILOT_TEXT:-}" ]]; then
  echo "Set only one of PILOT_ACTS and PILOT_TEXT." >&2
  exit 2
elif [[ -z "${PILOT_ACTS:-}" ]]; then
  : "${PILOT_TEXT:?Set PILOT_ACTS or PILOT_TEXT}"
  [[ -s "$PILOT_TEXT" && -f "$PILOT_TEXT" && -r "$PILOT_TEXT" ]] || {
    echo "PILOT_TEXT must be a readable, nonempty JSONL file." >&2
    exit 2
  }
  [[ "${PILOT_DATASET_REVISION:-}" =~ ^[0-9a-f]{40}$ ]] || {
    echo "Set PILOT_DATASET_REVISION to the staged Pile data's 40-character commit SHA." >&2
    exit 2
  }
fi

export PYTHONPATH="$PWD/src"
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TMPDIR="$XDG_CACHE_HOME/tmp"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"

MODEL=EleutherAI/pythia-160m
MODEL_REV=50f5173d932e8e61f858120bcb800b97af589f46
RESULTS="$PWD/results/pilot/$SLURM_JOB_ID"
mkdir -p "$(dirname "$RESULTS")"
mkdir "$RESULTS"

if [[ -z "${PILOT_ACTS:-}" ]]; then
  PILOT_ACTS="$RESULTS/acts"
  srun "$PYTHON" -m stsae.cache_acts --model "$MODEL" --model-revision "$MODEL_REV" \
    --layer 9 --tokens 2000000 --text "$PILOT_TEXT" \
    --dataset-revision "$PILOT_DATASET_REVISION" --out "$PILOT_ACTS"
  "$PYTHON" -m stsae.data.activations "$PILOT_ACTS" --manifest
fi

"$PYTHON" - "$PILOT_ACTS" "$MODEL" "$MODEL_REV" <<'PY'
import math
import sys
from pathlib import Path

from stsae.data.activations import CacheMeta, check_provenance, shard_path

root = Path(sys.argv[1])
meta = CacheMeta.load(root)
if (meta.model_name, meta.model_revision, meta.layer, meta.window_len, meta.d_model) != (
    sys.argv[2], sys.argv[3], 9, 256, 768
):
    sys.exit(f"{root}: expected pinned standard Pythia-160M at hidden_states[9]")
if meta.n_tokens < 1_000_000 or not math.isfinite(meta.scale) or meta.scale <= 0:
    sys.exit(f"{root}: need at least 1M cached tokens and a valid activation scale")
expected = {shard_path(root, i) for i in range(meta.n_shards)}
# shortcut: reused caches must be verified before submission, rehash here if that contract changes.
if not expected or set(root.glob("shard_*.safetensors")) != expected or not (root / "manifest.json").is_file():
    sys.exit(f"{root}: incomplete cache or missing manifest")
check_provenance(vars(meta), resolve=False)
PY

started=$SECONDS
srun "$PYTHON" -m stsae.train --config configs/base.yaml --no-resume --results "$RESULTS" \
  --ckpt-dir "$RESULTS/ckpt" \
  --set "device=cuda" "data.root=$PILOT_ACTS" "data.layer=9" \
        "data.pin.model_name=$MODEL" "data.pin.model_revision=$MODEL_REV" \
        "train.total_tokens=1000000" "model.n_atoms=256" "model.k=5" \
        "model.kernel_width=4" "wandb.enabled=false" "tag=pilot"

"$PYTHON" - "$RESULTS" "$((SECONDS - started))" <<'PY'
import json
import sys
from pathlib import Path

[path] = Path(sys.argv[1]).glob("*/metrics.json")
metrics = json.loads(path.read_text())
fve, writes = metrics["fve"], metrics["measured_writes_mean"]
passed = 0.5 < fve <= 1.0 and 18 <= writes <= 22
print(f"Pythia pilot {'PASS' if passed else 'FAIL'} | tokens={metrics['tokens']:,} | "
      f"training FVE={fve:.4f} | writes/token={writes:.3f} | training_seconds={sys.argv[2]}")
print(f"Metrics: {path}")
sys.exit(0 if passed else 1)
PY
