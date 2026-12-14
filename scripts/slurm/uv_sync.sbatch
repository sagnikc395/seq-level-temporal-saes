#!/bin/bash
#SBATCH --job-name=stsae-uv-sync
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/misc/%x-%j.out
#
# Build the shared venv as a batch job rather than on a login node -- torch is
# a ~2.5 GB download and three people doing it interactively on the same login
# node is how you get a talking-to from RC.
#
#   mkdir -p logs/misc
#   sbatch scripts/slurm/uv_sync.sbatch                       # cluster + eval extras
#   sbatch scripts/slurm/uv_sync.sbatch --extra cluster --extra eval --extra dev --extra judge
# The judge request installs the pinned, CUDA 13-compatible vLLM used by
# Stage 2 after the locked project dependencies; uv.lock's historical vLLM
# 0.2.5 entry is not compatible with the locked PyTorch 2.14 runtime.
#
# NOTE: this partition has outbound network. Compute nodes do not, which is why
# every job that needs weights or packages has to have them already cached.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
cd "$STSAE_REPO"
ARGS=("$@")
SYNC_ARGS=()
INSTALL_STAGE2_JUDGE=0
if [[ ${#ARGS[@]} -eq 0 ]]; then
  SYNC_ARGS=(--extra cluster --extra eval --extra dev)
else
  index=0
  while (( index < ${#ARGS[@]} )); do
    case "${ARGS[$index]}" in
      --extra)
        next_index=$((index + 1))
        if [[ "${ARGS[$next_index]:-}" == judge ]]; then
          INSTALL_STAGE2_JUDGE=1
        else
          SYNC_ARGS+=("${ARGS[$index]}")
          if (( next_index < ${#ARGS[@]} )); then
            SYNC_ARGS+=("${ARGS[$next_index]}")
          fi
        fi
        index=$((index + 2))
        ;;
      --extra=judge)
        INSTALL_STAGE2_JUDGE=1
        index=$((index + 1))
        ;;
      *)
        SYNC_ARGS+=("${ARGS[$index]}")
        index=$((index + 1))
        ;;
    esac
  done
fi
echo "node=$(hostname) venv=$UV_PROJECT_ENVIRONMENT"
uv sync --link-mode=copy ${SYNC_ARGS[@]+"${SYNC_ARGS[@]}"}
stsae_activate
python -c "import stsae, torch; print('stsae ok, torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if (( INSTALL_STAGE2_JUDGE )); then
  uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" \
    --torch-backend=cu130 "vllm==0.34.0"
  vllm download-kernels
  python -c "import vllm; print('Stage 2 judge vLLM', vllm.__version__)"
fi
