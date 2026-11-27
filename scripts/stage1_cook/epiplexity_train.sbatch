#!/bin/bash
# One epiplexity run (#16): a small Conv-SAE on a cached activation set, natural or within-window-shuffled order.
# A seed pair = the same SEED with ORDER=natural and ORDER=shuffled: same windows in the same order, same budget, same schedule.
# data.shuffle_from = KW-1: only the positions the loss scores are permuted (so both orders score the same vectors).
# Env: ACTS (cache dir), SEED, ORDER (natural|shuffled), RES (results root), COND (label: real, c1, c2_lam0.5, ...; default real),
#      TOKENS (default 50M), KW (kernel width, default 8), NK (k override), PERM_SEED (shuffle generator seed; default SEED),
#      DEVICE (cpu to force CPU; then submit with --gres=gpu:0), EXTRA (more --set overrides).
# Never resumes (the amendment refuses resumed runs) and never overwrites: the checkpoint dir and tag are keyed by COND/ORDER/SEED/PERM.
#   ACTS=$HOME/stsae_epi/acts50M RES=$HOME/stsae_epi/results SEED=0 ORDER=natural sbatch scripts/stage1_cook/epiplexity_train.sbatch
#SBATCH --job-name=epi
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
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONPATH="${STSAE_SRC:-$SLURM_SUBMIT_DIR/repo/src}"
case "${ORDER}" in natural) SHUF=false ;; shuffled) SHUF=true ;; *) echo "ORDER must be natural|shuffled"; exit 2 ;; esac
if [ "${DEVICE}" != cpu ]; then
  python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)" || { echo CUDA_UNAVAILABLE; exit 3; }
fi
COND="${COND:-real}"; KW="${KW:-8}"; PS="${PERM_SEED:-${SEED}}"
TAG="epi_${COND}_${ORDER}_p${PS}"
CKPT="${RES}/ckpt_${TAG}_s${SEED}"
if ls "${RES}"/*-s${SEED}-${TAG}/metrics.json >/dev/null 2>&1 || [ -e "${CKPT}" ]; then echo "REFUSED: ${TAG} seed ${SEED} already exists"; exit 4; fi
echo "node=$(hostname) cond=${COND} order=${ORDER} seed=${SEED} perm_seed=${PS} kw=${KW} acts=${ACTS} tokens=${TOKENS:-50000000} ckpt=${CKPT}"
python -m stsae.train --config repo/configs/base.yaml --results "${RES}" --ckpt-dir "${CKPT}" --no-resume --set \
  arm=conv seed="${SEED}" tag="${TAG}" model.kernel_width="${KW}" ${NK:+model.k=${NK}} ${DEVICE:+device=${DEVICE}} \
  data.kind=cached data.root="${ACTS}" data.drop_sink=true data.shuffle_tokens="${SHUF}" data.shuffle_from=$((KW-1)) data.perm_seed="${PS}" \
  train.total_tokens="${TOKENS:-50000000}" train.log_every=1 wandb.enabled=false ${EXTRA}
