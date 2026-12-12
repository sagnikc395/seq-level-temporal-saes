#!/bin/bash
#SBATCH --job-name=dd-manifest
#SBATCH --partition=gtx
#SBATCH --gres=gpu:0
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --output=/nfs/cook-home/dparpani/stsae_base/logs/ddmanifest-%j.out
# Runs after BOTH cache arrays (afterany).  Refuses to continue unless every shard exists, then builds + verifies the manifest.
set -eo pipefail
source $HOME/stsae_base/scripts/env_dd.sh
cd $B/repo
N=$(ls $ACTS/shard_*.safetensors 2>/dev/null | wc -l)
echo "shards present: $N (want 501)"
[ "$N" = 501 ] || { echo "CACHE INCOMPLETE"; exit 1; }
python - <<PY
# every shard must be a complete [4096,256,768] bf16 tensor (last one the remainder); a truncated file has a valid header but too few bytes
import json, os, sys
from safetensors import safe_open
m = json.load(open("$ACTS/meta.json")); full, rem = 4096, m["n_windows"] - 4096 * (m["n_shards"] - 1); bad = []
for i in range(m["n_shards"]):
    p = "$ACTS/shard_%05d.safetensors" % i
    sh = safe_open(p, "pt").get_slice("acts").get_shape(); want = [full if i < m["n_shards"] - 1 else rem, 256, 768]
    if sh != want or os.path.getsize(p) < want[0] * 256 * 768 * 2: bad.append((p, sh, os.path.getsize(p)))
print("shard shape/size check:", "OK" if not bad else bad[:5]); sys.exit(1 if bad else 0)
PY
python -m stsae.data.activations --manifest $ACTS
python -m stsae.data.activations --verify $ACTS
python -c "import json;m=json.load(open('$ACTS/meta.json'));print({k:m[k] for k in ('model_name','model_revision','layer','scale','n_tokens','n_shards','n_windows','dataset_revision')})"
touch $B/status/cache_dd.done
