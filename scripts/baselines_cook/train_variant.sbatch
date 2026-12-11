#!/bin/bash
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:55:00
set -eo pipefail
# usage: sbatch train_variant.sbatch TAG ARM SEED BUDGET_M BATCH_WINDOWS SCHEDULE   (diagnostic variants of the baseline recipe)
source $HOME/stsae_base/scripts/env.sh
TAG=$1; ARM=$2; SEED=$3; BUD=$4; BATCH=$5; SCHED=$6
LABEL=${ARM}-s${SEED}-b${BUD}M-$TAG
[ -f $B/status/$LABEL.done ] && { echo "$LABEL already complete"; exit 0; }
cd $B/repo
SET="arm=$ARM seed=$SEED model.kernel_width=1 model.n_atoms=feature_matched model.k=20 \
  data.root=$ACTS data.layer=9 data.pin.model_revision=$MODEL_REV data.pin.dataset_revision=$DS_REV wandb.enabled=false accounting.enforce_write_budget=false \
  train.total_tokens=$((BUD*1000000)) data.batch_size=$BATCH train.batch_size=$BATCH train.lr_schedule=$SCHED train.warmup_steps=1000 run_id=bt16k-$LABEL"
echo "node=$(hostname) label=$LABEL batch=$BATCH sched=$SCHED"; nvidia-smi -L | head -1 || true
python -m stsae.train --config configs/base.yaml --results $RESULTS --set $SET
touch $B/status/$LABEL.trained
python -m stsae.evaluate --results $RESULTS --acts $ACTS --layer 9 --runs bt16k-$LABEL --batch-size 16 --n-batches 256
touch $B/status/$LABEL.done
