#!/bin/bash
# Fresh structural pairs (CPU work; COOK has no CPU partition, so a gtx slot is requested and not used). Run from ~/stsae_stage1.
#SBATCH --job-name=s1-wsbuild
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/wsbuild-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
R=runs/workshop/rep01
SH="$HOME/corpora/pile-unc/train/01.jsonl.zst"
exp=09c7fdc7e925b35211d9cc33932ba456f68e4094bae9f0df5dfafd86929d836b
got=$(sha256sum "$SH" | cut -d" " -f1); echo "shard sha256=$got"; [ "$got" = "$exp" ] || { echo "SHARD HASH MISMATCH (expected $exp)"; exit 2; }
which zstd || { echo "no zstd on $(hostname)"; exit 3; }
python scripts/stage1_cook/workshop_build.py --shard "$HOME/corpora/pile-unc/train/01.jsonl.zst" --old-jsonl data/behaviors/structural_v1.jsonl \
  --old-hashes $R/excl/old_structural_doc_hashes.txt --blacklist $R/excl/blacklist_hashes.txt --out-dir $R/data --seed 20261129
