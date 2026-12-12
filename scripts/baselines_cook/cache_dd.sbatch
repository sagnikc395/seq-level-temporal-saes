#!/bin/bash
#SBATCH --job-name=dd-cache
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=05:50:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/nfs/cook-home/dparpani/stsae_base/logs/ddcache-%A_%a.out
# Deduped hook-9 cache, byte-for-byte the same layout as acts525M (same seed, 4096 windows/shard, 525M tokens, 501 shards).
# Idempotent per task: a task that finished writes status/ddcache.<id>.done and is skipped on the retry array; an unfinished task redoes its
# whole shard range (save_file overwrites, so a half-written shard from a killed task is replaced).
set -eo pipefail
source $HOME/stsae_base/scripts/env_dd.sh
cd $B/repo
T=$SLURM_ARRAY_TASK_ID
[ -f $B/status/ddcache.$T.done ] && { echo "task $T already done"; exit 0; }
python -m stsae.cache_acts --model $MODEL --layer 9 --tokens 525000000 --out $ACTS \
  --n-tasks 24 --task-id $T \
  --model-revision $MODEL_REV --dataset-revision $DS_REV
touch $B/status/ddcache.$T.done
