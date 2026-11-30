#!/bin/bash
# AxBench control (#10), steps that read NO AxBench test label: (1) driver reproduces the committed structural and entities G exactly, (2) label-free dryrun.
#SBATCH --job-name=s1-axprep
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook034,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/axprep-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
cd "$HOME/stsae_axbench"; export PYTHONPATH="$HOME/stsae_axbench/src"
echo "git_head=$(git rev-parse HEAD)"
set -e
for B in structural entities; do
  python -m stsae.measure.control_arm --run-id "s1-$B-v1_20261109" --runs-dir "$HOME/stsae_stage1/runs" --B 10000 --seed 20261111 \
    --rule "$B" --check-against docs/stage1_evidence/raw/gap_A_v1_20261109.json --check-behavior "$B"
done
python -m stsae.measure.run_behavior --behavior axbench --mode dryrun --acts-dir runs/acts/s1-axbench-v3_20261130/axbench \
  --input-file data/behaviors/axbench_concept_v3.jsonl --run-id dryrun_axbench --runs-dir runs
echo "prep done $(date -u +%FT%TZ)"
