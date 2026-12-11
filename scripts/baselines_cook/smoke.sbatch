#!/bin/bash
#SBATCH --job-name=bt-smoke
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/cook-home/dparpani/stsae_base/logs/smoke-%j.out
# (1) 1M-token BatchTopK smoke gate: FVE > 0.5.  (2) resume test: stop at step 100, rerun to step 244 on the same run
# directory; the log must say "resumed from ... at step 100" and "loader stream reseeded".
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
cd $B/repo
R=$B/smoke_results; rm -rf $R; mkdir -p $R
COMMON="arm=batchtopk seed=0 run_id=smoke-bt model.kernel_width=1 model.n_atoms=feature_matched model.k=20 \
  data.root=$ACTS data.layer=9 data.pin.model_revision=$MODEL_REV data.pin.dataset_revision=$DS_REV wandb.enabled=false train.ckpt_every=50 accounting.enforce_write_budget=false train.log_every=20"
python -m stsae.train --config configs/base.yaml --results $R --set $COMMON train.max_steps=100 2>&1 | tail -3
python -m stsae.train --config configs/base.yaml --results $R --set $COMMON train.max_steps=245 2>&1 | tee $B/logs/smoke_resume.txt | grep -E "resumed|reseeded|tok_per_s" | tail -4
python - <<PY
import json
m=json.load(open("$R/smoke-bt/metrics.json")); print("SMOKE", {k:m[k] for k in ("step","tokens","fve") if k in m})
assert m["fve"]>0.5, "smoke FVE gate failed"
print("writes", {k:m[k] for k in m if "write" in k or "l0" in k or "alive" in k})
PY
grep -q "resumed from .* at step 100" $B/logs/smoke_resume.txt && grep -q "reseeded" $B/logs/smoke_resume.txt && echo "RESUME TEST: ok" || { echo "RESUME TEST: FAILED"; exit 1; }
touch $B/status/smoke.done
