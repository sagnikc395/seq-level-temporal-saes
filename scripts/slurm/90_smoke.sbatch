#!/bin/bash
#SBATCH --job-name=stsae-smoke
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/train/%x-%j.out
# 1M tokens, M=256, ~10 min. FVE must exceed 0.5 or something is wrong
# before the grid burns ~90 A100-hours (PLAN.md 10).
#
#   mkdir -p logs/train && sbatch scripts/slurm/90_smoke.sbatch
#
# The threshold is enforced at the bottom of this file: the job exits non-zero
# when FVE <= 0.5, so an afterok dependency (scripts/slurm/pipeline.sh) stops
# the grid rather than merely recording a bad number. preflight.sh reads the
# same value back out of $STSAE_RESULTS/smoke and warns.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
stsae_cuda
stsae_activate
cd "$STSAE_REPO"

srun python -m stsae.train --config configs/base.yaml \
  --results "${STSAE_RESULTS}/smoke" \
  --set "data.root=${STSAE_ACTS}" "train.total_tokens=1000000" \
        "model.n_atoms=256" "model.k=5" "model.kernel_width=4" \
        "wandb.enabled=false" "tag=smoke"

echo
echo "== smoke verdict"
python - "${STSAE_RESULTS}/smoke" <<'PY'
import json, sys
from pathlib import Path
best = max((json.loads(p.read_text()).get("fve", -1) for p in Path(sys.argv[1]).glob("*/metrics.json")),
           default=None)
if best is None:
    sys.exit("no metrics.json under the smoke results dir")
print(f"FVE = {best:.4f}   gate = 0.5   {'PASS' if best > 0.5 else 'FAIL'}")
sys.exit(0 if best > 0.5 else 1)
PY
