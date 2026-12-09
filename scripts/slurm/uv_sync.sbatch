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
#   sbatch scripts/slurm/uv_sync.sbatch --extra judge         # anything else
#
# NOTE: this partition has outbound network. Compute nodes do not, which is why
# every job that needs weights or packages has to have them already cached.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
cd "$STSAE_REPO"
EXTRAS=("$@")
[[ ${#EXTRAS[@]} -eq 0 ]] && EXTRAS=(--extra cluster --extra eval --extra dev)
echo "node=$(hostname) venv=$UV_PROJECT_ENVIRONMENT"
uv sync --link-mode=copy "${EXTRAS[@]}"
stsae_activate
python -c "import stsae, torch; print('stsae ok, torch', torch.__version__, 'cuda', torch.cuda.is_available())"
