#!/bin/bash
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:55:00
#SBATCH --requeue
#SBATCH --open-mode=append
# EXPLORATORY diagnostic at 50M tokens, seed 0, non-deduped hook 9.  usage: diag_run.sbatch LABEL override1 override2 ...   (resumable, never overwrites)
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
LABEL=$1; shift
RUN=bt16k-diag-$LABEL-s0-b50M-nd
[ -f $B/status/diag-$LABEL.done ] && { echo "$LABEL already complete"; exit 0; }
cd $B/repo
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; touch $B/status/badnode.$(hostname -s); exit 1; }
echo "node=$(hostname) diag=$LABEL overrides=$* job=$SLURM_JOB_ID"
if [ ! -f $B/status/diag-$LABEL.trained ]; then
  python -m stsae.train --config configs/base.yaml --results $RESULTS --set seed=0 "$@" \
    data.root=$ACTS data.layer=9 data.pin.model_name=EleutherAI/pythia-160m data.pin.model_revision=$MODEL_REV data.pin.dataset_revision=$DS_REV \
    wandb.enabled=false accounting.enforce_write_budget=false train.total_tokens=50000000 run_id=$RUN
  touch $B/status/diag-$LABEL.trained
fi
python -m stsae.evaluate --results $RESULTS --acts $ACTS --layer 9 --runs $RUN --batch-size 16 --n-batches 64
touch $B/status/diag-$LABEL.done
