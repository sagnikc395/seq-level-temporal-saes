#!/bin/bash
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:55:00
#SBATCH --requeue
#SBATCH --open-mode=append
# runs50/diag_seed.sbatch with a token-budget argument.  usage: diag_budget.sbatch SEED BUDGET_M LABEL override1 override2 ...
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
SEED=$1; BUD=$2; LABEL=$3; shift 3
RUN=bt16k-diag-$LABEL-s$SEED-b${BUD}M-nd
S=$B/status/diag3-$LABEL-s$SEED-b${BUD}M
[ -f $S.done ] && { echo "$RUN already complete"; exit 0; }
[ -d $RESULTS/$RUN ] && [ ! -f $S.started ] && { echo "$RESULTS/$RUN exists and is not from this script: refusing"; exit 1; }
cd $B/repo
python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA unavailable on $(hostname)"; touch $B/status/badnode.$(hostname -s); exit 1; }
echo "node=$(hostname) run=$RUN overrides=$* job=$SLURM_JOB_ID start=$(date +%T)"
if [ ! -f $S.trained ]; then
  touch $S.started
  python -m stsae.train --config configs/base.yaml --results $RESULTS --set seed=$SEED "$@" \
    data.root=$ACTS data.layer=9 data.pin.model_name=EleutherAI/pythia-160m data.pin.model_revision=$MODEL_REV data.pin.dataset_revision=$DS_REV \
    wandb.enabled=false accounting.enforce_write_budget=false train.total_tokens=$((BUD*1000000)) run_id=$RUN
  touch $S.trained
fi
python -m stsae.evaluate --results $RESULTS --acts $ACTS --layer 9 --runs $RUN --batch-size 16 --n-batches 64
touch $S.done
echo "done $(date +%T)"
