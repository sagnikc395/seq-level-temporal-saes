#!/bin/bash
# AxBench control dataset (text only). Run from ~/stsae_stage1.
#SBATCH --job-name=s1-axbuild3
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=cook033,cook034,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/axbuild3-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
python scripts/stage1_cook/axbench_build.py --root "$HOME/corpora/axbench" --out runs/axbench/v3/axbench_concept_v3.jsonl
