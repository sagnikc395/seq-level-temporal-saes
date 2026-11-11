# Stage 1 on COOK: shared environment. Source inside a job, from ~/stsae_stage1.
# Uses the llm-r580 module as is (torch, transformers, sklearn, scipy, numpy, yaml, datasets).
# No pip install: the package is run from src/ (pyproject pins python<3.13, COOK has 3.13).
. /etc/profile
module purge
module load llm-r580/2026.09
export PYTHONPATH="$HOME/stsae_stage1/src:${PYTHONPATH:-}"
export HF_HOME="$HOME/hf_cache"
export HF_HUB_OFFLINE=1            # compute nodes: weights must already be in HF_HOME
export TOKENIZERS_PARALLELISM=false
cd "$HOME/stsae_stage1"
# Pipeline B (deduped, Persistent-SAEs-aligned). Pipeline A uses the non-deduped pin below.
export MODEL_B_NAME="EleutherAI/pythia-160m-deduped"
export MODEL_B_REV="582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"
export MODEL_A_NAME="EleutherAI/pythia-160m"
export MODEL_A_REV="50f5173d932e8e61f858120bcb800b97af589f46"
# Canonical numerics (Opus plan 2026-11-11): ONE BLAS thread per fit. The sklearn lbfgs fits are
# small (2000 x 768..6144); multithreaded BLAS oversubscribes and was ~17x slower in the smoke test.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
