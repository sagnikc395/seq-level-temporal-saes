#!/usr/bin/env bash
# Run on the login node before submitting a Stage 2 scoring job.
set -euo pipefail
REPO="${STSAE_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$REPO/scripts/slurm/_setup.sh"
stsae_activate
cd "$STSAE_REPO"
python -m stsae.steer.judge --check --cache-dir "$HF_HOME"
