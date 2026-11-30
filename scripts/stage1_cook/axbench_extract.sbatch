#!/bin/bash
# AxBench control (#10): extract hooks 0,4,9,11 of the NON-deduped model (Stage 1 pipeline A) for the frozen v3 set.
# Reads no label. Run from ~/stsae_axbench.  Criterion: PREREGISTRATION.md section 10, row 2026-11-30.
#SBATCH --job-name=s1-axextract
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --exclude=cook033,cook034,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/axextract-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
cd "$HOME/stsae_axbench"; export PYTHONPATH="$HOME/stsae_axbench/src"
[ -z "$(git status --porcelain src configs)" ] || { echo "FATAL: src/configs dirty"; exit 3; }
echo "git_head=$(git rev-parse HEAD) node=$(hostname)"
RID="s1-axbench-v3_20261130"
OUT="runs/acts"
[ ! -e "$OUT/$RID" ] || { echo "FATAL: $OUT/$RID exists (never overwrite)"; exit 3; }
# 1) the file was built with the deduped tokenizer; the model that reads it is the non-deduped one. Stop if the ids differ.
python - <<PY
import json, os
from transformers import AutoTokenizer
a = AutoTokenizer.from_pretrained(os.environ["MODEL_B_NAME"], revision=os.environ["MODEL_B_REV"])
b = AutoTokenizer.from_pretrained(os.environ["MODEL_A_NAME"], revision=os.environ["MODEL_A_REV"])
n = bad = 0
for line in open("data/behaviors/axbench_concept_v3.jsonl"):
    r = json.loads(line); t = r["text"]
    n += 1; bad += a.encode(t) != b.encode(t)
print(f"tokenizer_check records={n} differing={bad}")
assert bad == 0, "deduped and non-deduped tokenizers disagree on this set"
PY
[ $? -eq 0 ] || exit 4
T0=$(date +%s)
python -m stsae.measure.extract --behavior axbench --hooks 0,4,9,11 --run-id "$RID" --out-dir "$OUT" \
  --batch-size 32 --model-name "$MODEL_A_NAME" --model-revision "$MODEL_A_REV" --device cuda
echo "extract_seconds=$(( $(date +%s)-T0 ))"; du -sh "$OUT/$RID"
