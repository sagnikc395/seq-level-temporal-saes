#!/bin/bash
# HISTORICAL (v2 draw): run with the v2 EXCLUDE_WORDS, which the module no longer has (the additions are listed in docs/stage1_results.md), so this does not rebuild v2. Kept as the record of what was read and when. The frozen set is built by axbench_build_v3.sbatch.
# AxBench control dataset (text only). Run from ~/stsae_stage1.
#SBATCH --job-name=s1-axbuild2
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=cook033,cook034,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/axbuild2-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
python scripts/stage1_cook/axbench_build.py --root "$HOME/corpora/axbench" --out runs/axbench/v2/axbench_concept_v2.jsonl
