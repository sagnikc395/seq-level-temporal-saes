#!/bin/bash
#SBATCH --job-name=ctx15
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --exclude=cook033,cook034,cook037
#SBATCH --output=ctx15-%j.out
# usage: sbatch --export=ALL,TAG=nd|dd,RUN=bt16k-batchtopk-s0-b500M[-dd] ctx15.sbatch   (submit from $B/ctx15)
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
export MODEL=EleutherAI/pythia-160m            # env.sh never sets MODEL; env_dd.sh overrides it below
[ "$TAG" = "dd" ] && source $HOME/stsae_base/scripts/env_dd.sh
C=$B/ctx15
cd $C/repo                                   # a clone of main at b9d67c5, so the CSV records the real commit
git rev-parse HEAD | grep -q "^b9d67c5" || { echo "repo is not b9d67c5"; exit 1; }
export PYTHONPATH=$C/repo/src
python - <<'PY'
import hashlib
want = {"context_correction.py": "0d04cff04fbaa5616f885117c1d05a938892775d60166a4b5ebc989041e928bf",
        "lag_lift.py": "d640c231d9841cd5c4fd8e93b533023d45557f44db5db7daf3d0e1f38d580a27"}
for f, h in want.items():
    assert hashlib.sha256(open(f"src/stsae/measure/{f}", "rb").read()).hexdigest() == h, f"{f} is not the frozen file"
assert hashlib.sha256(open("../PREREG_AMENDMENT_DRAFT.md", "rb").read()).hexdigest() == "14024c9785d9c455e39ae1bb1c964f982b8a8e04468c68676530a341168ce9ad", "amendment text is not the frozen one"
print("frozen code and amendment hashes match")
PY
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; exit 1; }
SCALE=$(python -c "from stsae.data.activations import CacheMeta; print(CacheMeta.load('$ACTS').scale)")
echo "model=$MODEL rev=$MODEL_REV scale=$SCALE run=$RUN"
echo "start extraction $(date +%T)"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python $C/extract_pile10k.py $MODEL $MODEL_REV 127bfedcd5047750df5ccf3a12979a47bfa0bafa $C/pile10k_hs9_$TAG.pt
echo "start measurement $(date +%T)"
python -m stsae.measure.context_correction --run $RESULTS/$RUN --acts $C/pile10k_hs9_$TAG.pt --hs-index 9 --scale $SCALE --out $C/context_correction_$TAG.csv
echo "done $(date +%T)"
