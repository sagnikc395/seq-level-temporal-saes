#!/usr/bin/env bash
# The whole Stage 3 run as one dependency chain, submitted from a Unity LOGIN
# node. Nothing here runs work itself; it queues the existing sbatch files in
# order and wires --dependency between them.
#
#   source env.sh
#   bash scripts/slurm/pipeline.sh --dry-run     # chain with a 100-step grid
#   bash scripts/slurm/pipeline.sh               # the real thing
#   bash scripts/slurm/pipeline.sh --from smoke  # cache already exists and is checked
#
#   cache   00_cache_acts.sbatch   8-task GPU array, ~230 GB   (skipped if the cache is complete)
#   check   05_check_acts.sbatch   CPU, afterok:cache          -> $STSAE_RESULTS/ACTS_CHECK.md
#   smoke   90_smoke.sbatch        1 GPU, afterok:check        -- FVE must exceed 0.5
#   grid    train_grid.sh          the array(s), afterok:smoke
#   eval    20_eval_core.sbatch    afterany:grid
#   tables  30_tables.sbatch       afterok:eval
#   sync    35_sync.sbatch         afterok:tables -- the three frozen files off scratch (#54)
#
# --from {cache|check|smoke|grid|eval|tables|sync} starts partway in.
#
# THE SMOKE GATE IS A DEPENDENCY, NOT A SUGGESTION: 90_smoke.sbatch exits
# non-zero when FVE <= 0.5, and the grid waits on afterok, so a smoke run that
# trains fine and reconstructs badly stops the chain instead of costing ~90
# A100-hours. afterok also leaves the grid queued-but-dead on a crash, which
# --kill-on-invalid-dep turns into a clean cancellation.
set -euo pipefail

cd "${STSAE_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_ladder.sh
source "$HERE/_ladder.sh"

FROM=cache
DRY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "!! unknown argument $1" >&2; exit 2 ;;
  esac
done

STAGES=(cache check smoke grid eval tables sync)
# shellcheck disable=SC2076
[[ " ${STAGES[*]} " =~ " $FROM " ]] || { echo "!! --from must be one of: ${STAGES[*]}" >&2; exit 2; }
started=0
want() { [[ "$1" == "$FROM" ]] && started=1; (( started )); }

require_env || exit 1
read -r -a COMMON <<<"$(sbatch_common)"
DEP=""

submit() {  # submit <logdir> <jobname> <dep-kind> <sbatch args...>
  local logs jobname kind
  logs="$(log_dir "$1")"; jobname="$2"; kind="$3"; shift 3
  local args=(--parsable "${COMMON[@]+"${COMMON[@]}"}" --job-name="$jobname" -o "$logs/%x-%j.out")
  [[ -n "$DEP" ]] && args+=(--dependency="${kind}:${DEP}" --kill-on-invalid-dep=yes)
  sbatch "${args[@]}" "$@"
}

echo "== pipeline from '$FROM'$( ((DRY)) && echo ' (dry run)')"

# ------------------------------------------------------------------- cache
if want cache; then
  if [[ -f "${STSAE_ACTS}/meta.json" ]] \
     && python -c "
import json,sys; from pathlib import Path
r=Path('$STSAE_ACTS'); m=json.loads((r/'meta.json').read_text())
sys.exit(0 if len(list(r.glob('shard_*.safetensors')))>=m['n_shards'] else 1)" 2>/dev/null; then
    echo "-- cache: already complete, skipping"
  else
    DEP=$(submit cache stsae-cache-acts afterok "$HERE/00_cache_acts.sbatch")
    echo "-- cache: $DEP"
  fi
fi

# ------------------------------------------------------------------- check
if want check; then
  DEP=$(submit cache stsae-check-acts afterok "$HERE/05_check_acts.sbatch")
  echo "-- check: $DEP"
fi

# ------------------------------------------------------------------- smoke
if want smoke; then
  DEP=$(submit train stsae-smoke afterok "$HERE/90_smoke.sbatch")
  echo "-- smoke: $DEP   (exits non-zero below FVE 0.5, so the grid waits on a real gate)"
fi

# -------------------------------------------------------------------- grid
if want grid; then
  # The grid is a launcher, not a single sbatch: it sizes rows and may submit
  # more than one array. Preflight is off here because the chain's own check
  # job has not run yet at submission time -- that is what afterok is for.
  GRID_ARGS=()
  (( DRY )) && GRID_ARGS+=(--dry-run)
  DEPEND="$DEP" NO_PREFLIGHT=1 CHAIN_EVAL=1 bash "$HERE/train_grid.sh" "${GRID_ARGS[@]+"${GRID_ARGS[@]}"}"
  echo
  echo "(eval, tables and sync were queued by train_grid.sh --  CHAIN_EVAL=1)"
  started=0  # train_grid.sh already chained eval + tables + sync; do not queue them twice
fi

# ------------------------------------------------------------- eval, tables
if want eval; then
  DEP=$(submit eval stsae-eval afterany "$HERE/20_eval_core.sbatch")
  echo "-- eval: $DEP"
fi
if want tables; then
  DEP=$(submit eval stsae-tables afterok "$HERE/30_tables.sbatch")
  echo "-- tables: $DEP"
fi
# Scratch is purged on a schedule; this is what survives it (#54).
if want sync; then
  DEP=$(submit eval stsae-sync afterok "$HERE/35_sync.sbatch")
  echo "-- sync: $DEP   (exits non-zero on an incomplete run, which is a report, not a partial copy)"
fi

echo
echo "queue:    squeue -u \$USER"
echo "progress: python scripts/slurm/gridinfo.py"
