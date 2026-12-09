#!/bin/bash
#SBATCH --job-name=stsae-pythia-setup
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=pythia-pilot-setup-%j.out
# Run sbatch scripts/slurm/91_pythia_pilot.sbatch from the Unity repo root.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
training=0
if [[ "${1:-}" == --train ]]; then
  training=1
fi

if [[ -z "${PILOT_ACTS:-}" && -z "${PILOT_TEXT:-}" ]]; then
  for cache in .cache/pythia-pilot-acts results/pilot/*/acts; do
    if [[ -f "$cache/meta.json" && -f "$cache/manifest.json" ]]; then
      PILOT_ACTS="$PWD/$cache"
      break
    fi
  done
  if [[ -z "${PILOT_ACTS:-}" && -r data/pile-pilot.jsonl && -r data/pile-pilot.revision ]]; then
    PILOT_TEXT="$PWD/data/pile-pilot.jsonl"
    PILOT_DATASET_REVISION=$(<data/pile-pilot.revision)
  fi
fi

if [[ -n "${PILOT_ACTS:-}" && -n "${PILOT_TEXT:-}" ]]; then
  echo "Set only one of PILOT_ACTS and PILOT_TEXT." >&2
  exit 2
elif [[ -n "${PILOT_TEXT:-}" ]]; then
  [[ -s "$PILOT_TEXT" && -f "$PILOT_TEXT" && -r "$PILOT_TEXT" ]] || {
    echo "PILOT_TEXT must be a readable, nonempty JSONL file." >&2
    exit 2
  }
  [[ "${PILOT_DATASET_REVISION:-}" =~ ^[0-9a-f]{40}$ ]] || {
    echo "Set PILOT_DATASET_REVISION to the staged Pile data's 40-character commit SHA." >&2
    exit 2
  }
elif [[ -n "${PILOT_ACTS:-}" && ( ! -f "$PILOT_ACTS/meta.json" || ! -f "$PILOT_ACTS/manifest.json" ) ]]; then
  echo "PILOT_ACTS must point to an existing cache with meta.json and manifest.json: $PILOT_ACTS" >&2
  exit 2
fi

export PYTHONPATH="$PWD/src"
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TMPDIR="$XDG_CACHE_HOME/tmp"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"

MODEL=EleutherAI/pythia-160m
MODEL_REV=50f5173d932e8e61f858120bcb800b97af589f46
if (( ! training )); then
  sync_flags=()
  if [[ -z "${PILOT_VENV:-}" ]]; then
    PILOT_VENV=$(mktemp -d "$XDG_CACHE_HOME/pythia-pilot.XXXXXXXX")
  else
    sync_flags=(--check --offline)
  fi
  export PILOT_VENV
  printf 'Pilot environment: %s\n' "$PILOT_VENV"
  UV_PROJECT_ENVIRONMENT="$PILOT_VENV" UV_CACHE_DIR="$XDG_CACHE_HOME/uv" \
    UV_PYTHON_INSTALL_DIR="$XDG_CACHE_HOME/uv-python" \
    uv sync --locked --extra pythia-pilot --no-install-project --link-mode=copy \
      ${sync_flags[@]+"${sync_flags[@]}"}
fi

PYTHON="${PILOT_VENV:?The setup job must provide the pilot environment}/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Pilot Python is missing: $PYTHON" >&2
  exit 2
fi

if (( training )); then
  export HF_HUB_OFFLINE=1
  if [[ -z "${PILOT_ACTS:-}" && -z "${PILOT_TEXT:-}" ]]; then
    echo "The CPU setup job must stage the pilot input before training." >&2
    exit 2
  fi
  RESULTS="$PWD/results/pilot/$SLURM_JOB_ID"
  mkdir -p "$(dirname "$RESULTS")"
  mkdir "$RESULTS"
  printf 'Pilot job %s on %s\nResults: %s\n' "$SLURM_JOB_ID" "$(hostname)" "$RESULTS"
fi

if (( training )) && [[ -z "${PILOT_ACTS:-}" ]]; then
  PILOT_ACTS="$RESULTS/acts"
  srun "$PYTHON" -m stsae.cache_acts --model "$MODEL" --model-revision "$MODEL_REV" \
    --layer 9 --tokens 2000000 --text "$PILOT_TEXT" \
    --dataset-revision "$PILOT_DATASET_REVISION" --out "$PILOT_ACTS"
  "$PYTHON" -m stsae.data.activations "$PILOT_ACTS" --manifest
fi

if [[ -n "${PILOT_ACTS:-}" ]]; then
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
fi

if (( ! training )); then
  if [[ -z "${PILOT_ACTS:-}" ]]; then
    HF_HUB_OFFLINE=0 "$PYTHON" - "$MODEL" "$MODEL_REV" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download

model, revision = sys.argv[1:]
files = HfApi().list_repo_files(model, revision=revision)
weights = next((name for name in ("model.safetensors", "pytorch_model.bin") if name in files), None)
if weights is None:
    sys.exit(f"{model}@{revision}: expected a single Pythia weights file")
snapshot_download(repo_id=model, revision=revision, allow_patterns=["*.json", "merges.txt", weights])
PY
    if [[ -z "${PILOT_TEXT:-}" ]]; then
      PILOT_DATASET_REVISION=3be90335b66f24456a5d6659d9c8d208c0357119
      PILOT_TEXT="$XDG_CACHE_HOME/pile-pilot-$SLURM_JOB_ID.jsonl"
      HF_HUB_OFFLINE=1 "$PYTHON" scripts/stage_pythia_pilot_text.py \
        --dataset-revision "$PILOT_DATASET_REVISION" --model-revision "$MODEL_REV" \
        --out "$PILOT_TEXT"
    fi
  fi
  export PILOT_ACTS PILOT_TEXT PILOT_DATASET_REVISION
  mkdir -p logs/train
  account_args=()
  if [[ -n "${SLURM_JOB_ACCOUNT:-}" ]]; then
    account_args=(--account="$SLURM_JOB_ACCOUNT")
  fi
  job=$(sbatch ${account_args[@]+"${account_args[@]}"} --parsable --export=ALL \
    --dependency="afterok:$SLURM_JOB_ID" --kill-on-invalid-dep=yes \
    --job-name=stsae-pythia-pilot --partition=gpu-preempt --gres=gpu:1 \
    --cpus-per-task=8 --mem=32G --time=00:30:00 --output="$PWD/logs/train/stsae-pythia-pilot-%j.out" \
    scripts/slurm/91_pythia_pilot.sbatch --train)
  job_id=${job%%;*}
  printf 'Submitted pilot %s\nJob log: %s/logs/train/stsae-pythia-pilot-%s.out\n' "$job" "$PWD" "$job_id"
  printf 'Check job status: sacct -j %s --format=JobID,State,ExitCode,Elapsed\n' "$job_id"
  exit 0
fi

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
