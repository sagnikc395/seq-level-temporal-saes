#!/bin/bash
# Byte-identity check for the cache-skip patch: unpatched 1 task == patched 2 tasks.
set -eo pipefail
. /etc/profile; module load llm-r580/2026.09; source $HOME/venvs/cs684/bin/activate
B=$HOME/stsae_base; T=$B/test_cache; rm -rf $T; mkdir -p $T
A="--layer 9 --tokens 131072 --windows-per-shard 64 --batch-size 16 --model-revision 50f5173d932e8e61f858120bcb800b97af589f46 --dataset-revision 3be90335b66f24456a5d6659d9c8d208c0357119"
PYTHONPATH=$B/repo_orig/src python -m stsae.cache_acts $A --out $T/one --n-tasks 1 --task-id 0
for t in 0 1; do PYTHONPATH=$B/repo/src python -m stsae.cache_acts $A --out $T/two --n-tasks 2 --task-id $t; done
cd $T; ls one | wc -l; ls two | wc -l
bad=0; for f in one/shard_*.safetensors; do n=$(basename $f); a=$(sha256sum one/$n | cut -d" " -f1); b=$(sha256sum two/$n | cut -d" " -f1); [ "$a" = "$b" ] || { echo "DIFF $n"; bad=1; }; done
python - <<PY
import json
a=json.load(open("one/meta.json")); b=json.load(open("two/meta.json"))
print("scale one/two:", a["scale"], b["scale"], "n_tokens", a["n_tokens"], b["n_tokens"])
PY
[ $bad = 0 ] && echo "CACHE SPLIT TEST: shards byte-identical" || echo "CACHE SPLIT TEST: FAILED"
