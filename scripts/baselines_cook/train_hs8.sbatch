#!/bin/bash
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:55:00
set -eo pipefail
# Layer test: the same BatchTopK recipe on the OLD hidden_states[8] 50M cache (standard Pythia-160M), default cosine schedule.
source $HOME/stsae_base/scripts/env.sh
ARM=$1; SEED=$2
LABEL=${ARM}-s${SEED}-b50M-hs8
[ -f $B/status/$LABEL.done ] && { echo "$LABEL already complete"; exit 0; }
A8=$HOME/stsae_epi/acts50M
cd $B/repo
SET="arm=$ARM seed=$SEED model.kernel_width=1 model.n_atoms=feature_matched model.k=20 \
  data.root=$A8 data.layer=8 wandb.enabled=false accounting.enforce_write_budget=false train.total_tokens=50000000 run_id=bt16k-$LABEL"
echo "node=$(hostname) label=$LABEL"; nvidia-smi -L | head -1 || true
python -m stsae.train --config configs/base.yaml --results $RESULTS --set $SET
touch $B/status/$LABEL.trained
python -m stsae.evaluate --results $RESULTS --acts $A8 --layer 8 --runs bt16k-$LABEL --batch-size 16 --n-batches 256
touch $B/status/$LABEL.done
