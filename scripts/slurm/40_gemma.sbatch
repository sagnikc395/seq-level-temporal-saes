#!/bin/bash
#SBATCH --job-name=stsae-gemma
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|vram40
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=logs/gemma/%x-%j.out
#
# The #34 stretch, as one job: Gemma-2-2B layer 12, three runs, the K=1 identity
# gate on the real runs, then the Stage 3 metrics and the comparison table.
#
#   mkdir -p logs/gemma
#   STSAE_CACHE_MODEL=google/gemma-2-2b STSAE_CACHE_LAYER=12 \
#     STSAE_CACHE_NAME=gemma2-2b-L12 STSAE_CACHE_TOKENS=37500000 \
#     sbatch scripts/slurm/00_cache_acts.sbatch       # the cache first, ~175 GB
#   sbatch scripts/slurm/40_gemma.sbatch              # then this
#
# Resources and ordering:
#   - The three runs are sequential inside one job on purpose: the identity gate
#     compares two of them and needs matching seeds and step counts, which is
#     easier to guarantee here than across three preemptible array tasks.
#   - Gemma-2-2B at d = 2304 is the reason for 96G: the shuffle buffer is 3x the
#     Pythia one (4096 windows x 256 x 2304 bf16 ~ 4.8 GB) and the K=1
#     dictionaries are 16384 x 2304.
#   - Results go to their own root. Mixing models in one results/ would put two
#     models' rows in one stage3/core.csv, which has no model column, and the
#     paired contrast table would pair a Gemma run against a Pythia one.
#
# This is a STRETCH row (#34). If the queue is tight it is cut before a Pythia
# seed is cut -- see WHERE_WE_ARE.md.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
stsae_cuda
stsae_activate
cd "$STSAE_REPO"

ACTS="${STSAE_ACTS_GEMMA:?set STSAE_ACTS_GEMMA to the Gemma cache root}"
OUT="${STSAE_RESULTS_GEMMA:?set STSAE_RESULTS_GEMMA}"
mkdir -p "$OUT"
export STSAE_CKPT="${STSAE_CKPT_ROOT}/gemma_${SLURM_JOB_ID:-0}"

echo "node=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} acts=$ACTS results=$OUT"

run() {  # run <name> <--set args...>
  local name="$1"; shift
  echo "== $name"
  srun python -m stsae.train \
    --config configs/gemma.yaml \
    --results "$OUT" \
    --ckpt-dir "${STSAE_CKPT}/${name}" \
    --set "data.root=${ACTS}" "wandb.dir=${WANDB_DIR}" "$@"
}

# The identity pair: a token-local BatchTopK baseline and a K=1 Conv-SAE at the
# same dictionary size, the same k and the same seed. param_matched at K=1 is
# 16384 // 1, so the two are the same size by construction (#29).
run batchtopk-k1 arm=batchtopk model.kernel_width=1 model.n_atoms=feature_matched model.k=20
run conv-k1      arm=conv     model.kernel_width=1

# One Conv-SAE K, the headline width (PREREGISTRATION.md 5 names K=4).
run conv-k4      arm=conv     model.kernel_width=4

# Derived from the config, not typed: a changed seed or dictionary size must not
# make the identity gate fail because it was handed the wrong two run ids.
IDS=$(python -c 'from stsae.train.config import load_config, run_id; \
pair = [["arm=batchtopk", "model.kernel_width=1", "model.n_atoms=feature_matched", "model.k=20"], \
        ["arm=conv", "model.kernel_width=1"]]; \
print(*(run_id(load_config("configs/gemma.yaml", overrides=o)) for o in pair))')
read -r BT_ID CONV_ID <<<"$IDS"
echo "identity pair: $BT_ID vs $CONV_ID"

# Gate first, numbers second: the identity gate is architecture-independent, so
# a failure here is a bug on the new model, not a result about it. It exits
# non-zero, which fails this job rather than quietly writing a table.
echo "== K=1 identity gate on the real Gemma runs (#29, #34)"
python -m stsae.evaluate --results "$OUT" --acts "$ACTS" --k1-identity \
  --runs "$BT_ID" "$CONV_ID"

echo "== core metrics, motif taxonomy, stage3/core.csv (#31)"
python -m stsae.evaluate \
  --results "$OUT" \
  --acts "$ACTS" \
  --model google/gemma-2-2b \
  --layer 12 \
  --n-batches 64

echo "== temporal use on the FIRST checkpoint of each run (#32, PLAN.md 7)"
python -m stsae.evaluate --results "$OUT" --first-checkpoint || \
  echo "!! onset gate flagged: >90% of kernels are onset on an early checkpoint"

echo "== tables"
python analysis/make_tables.py --results "$OUT" --out "${OUT}/tables"
python analysis/make_tables.py --results "$OUT" --stage 3 --out "${OUT}/tables"
