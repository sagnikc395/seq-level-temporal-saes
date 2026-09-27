#!/usr/bin/env bash
# Run from a LOGIN node only -- compute nodes cannot reach wandb.ai.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
wandb sync --sync-all "$WANDB_DIR" || true
