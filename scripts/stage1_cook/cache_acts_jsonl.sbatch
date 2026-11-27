#!/bin/bash
# Cache layer-8 activations from a local jsonl text file (COOK: compute nodes have no internet).
# Env: TEXT (jsonl with a "text" field), OUT (cache dir), TOKENS (default 50M), EXTRA (extra args).
#   mkdir -p logs && TEXT=data/pile_sae_s3.jsonl OUT=$HOME/stsae_epi/acts50M sbatch scripts/stage1_cook/cache_acts_jsonl.sbatch
# Resumable: re-submitting continues after the last finished shard. 2h cap (COOK rule): ~30-45 min for 50M tokens on a GTX 1080 Ti.
#SBATCH --job-name=cacheacts
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:55:00
#SBATCH --exclude=cook033,cook034,cook037,cook040
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
set +u
. /etc/profile
module purge
module load llm-r580/2026.09
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" HF_HOME="$HOME/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export STSAE_SRC="${STSAE_SRC:-$HOME/stsae_lag/repo_ro/src}"
echo "node=$(hostname) text=${TEXT} out=${OUT} tokens=${TOKENS:-50000000}"
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)" || { echo CUDA_UNAVAILABLE; exit 3; }
python scripts/stage1_cook/cache_acts_jsonl.py --text "${TEXT}" --out "${OUT}" --tokens "${TOKENS:-50000000}" ${EXTRA}
