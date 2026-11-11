#!/bin/bash
# After all four finals are complete: gap (confirmatory), control reader, BH reader. CPU only. Usage: PIPE=B sbatch analysis.sbatch
#SBATCH --job-name=s1-analysis
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=cook033,cook037,cook040
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --output=logs/analysis-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"; source scripts/stage1_cook/pipe.sh
preflight_git
set -e
python -m stsae.measure.gap --out-run-id "s1-gap-$FREEZE_ID" --runs-dir "$RUNS_ROOT" \
  --structural "s1-structural-$FREEZE_ID" --entities "s1-entities-$FREEZE_ID" \
  --langswitch "s1-langswitch-$FREEZE_ID" --B 10000 --seed 20261111
python -m stsae.measure.control_report --run-id "s1-persistence-$FREEZE_ID" --out-run-id "s1-control-$FREEZE_ID" \
  --gap-run-id "s1-gap-$FREEZE_ID" --freeze "$FREEZE_FILE" --runs-dir "$RUNS_ROOT"
python -m stsae.measure.bh_report --freeze-id "$FREEZE_ID" --out-run-id "s1-bh-$FREEZE_ID" \
  --gap-run-id "s1-gap-$FREEZE_ID" --freeze "$FREEZE_FILE" --runs-dir "$RUNS_ROOT"
echo "analysis done $(date -u +%FT%TZ)"
