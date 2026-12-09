#!/usr/bin/env bash
# Submit part or all of configs/grid.yaml, from a Unity LOGIN node.
#
#   source env.sh
#   bash scripts/slurm/train_grid.sh --dry-run        # 100 steps, 2 rows, no wandb  <- ALWAYS FIRST
#   bash scripts/slurm/train_grid.sh headline         # the K sweep (rows 6-20)
#   bash scripts/slurm/train_grid.sh                  # everything not already done
#   bash scripts/slurm/train_grid.sh baselines 21-35  # blocks, indices and ranges mix freely
#
# Selectors are block names from configs/grid.yaml (baselines, headline,
# pareto), bare indices, or `lo-hi` ranges.
# `python scripts/slurm/gridinfo.py` lists them with their current state.
#
# Options (environment):
#   FORCE=1           also resubmit rows that already finished
#   NO_PREFLIGHT=1    skip scripts/slurm/preflight.sh
#   PRINT_ONLY=1      show the sbatch commands, submit nothing
#   DEPEND=<jobid>    start only after that job succeeds
#   CHAIN_EVAL=1      queue 20_eval_core.sbatch + 30_tables.sbatch + 35_sync.sbatch afterwards
#   STSAE_PARTITION=gpu          not gpu-preempt (no requeue, longer queue wait)
#   STSAE_THROTTLE=4             max concurrent array tasks (default 8)
#   STSAE_MEM / STSAE_TIME       override the ladder for every row in this submit
#   STSAE_CONSTRAINT='vram80'    see _ladder.sh for how to list what Unity exposes
#
# WHY A LAUNCHER AND NOT JUST `sbatch --array=...`:
#   - #SBATCH directives cannot expand variables, so --account (Unity bills a PI
#     group) and the log directory have to be passed at submit time.
#   - slurm needs the -o directory to exist AT SUBMISSION, or 36 tasks write
#     slurm-<id>.out into the repo root.
#   - rows differ in size; this submits one array per size class instead of
#     sizing all 36 for the largest.
#   - resubmitting a finished row wastes an A100 for eight hours.
set -euo pipefail

cd "${STSAE_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_ladder.sh
source "$HERE/_ladder.sh"

DRY=0
SELECT=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    -*) echo "!! unknown flag $arg" >&2; exit 2 ;;
    *) SELECT+=("$arg") ;;
  esac
done
[[ ${#SELECT[@]} -eq 0 ]] && SELECT=(all)

require_env || exit 1

LOGS="$(log_dir train)"
export STSAE_TRAIN_LOGS="$LOGS"

# ------------------------------------------------------------------ preflight

if [[ -z "${NO_PREFLIGHT:-}" ]]; then
  bash "$HERE/preflight.sh" || {
    echo
    echo "!! preflight failed. Fix the FATAL lines, or NO_PREFLIGHT=1 to override." >&2
    exit 1
  }
  echo
fi

# ----------------------------------------------------------------- the rows

# A dry run is about proving the plumbing works, not about coverage: two rows,
# 100 steps, no wandb, tagged so the run_ids cannot be mistaken for real ones.
if (( DRY )); then
  SELECT=(0 6)
  export STSAE_MAX_STEPS="${STSAE_MAX_STEPS:-100}"
  echo "== DRY RUN: rows 0 and 6, ${STSAE_MAX_STEPS} steps, wandb off, tag=dryrun"
fi

TODO_FLAG=(--todo)
[[ -n "${FORCE:-}" ]] && TODO_FLAG=()
(( DRY )) && TODO_FLAG=()

ROWS=()
ROW_TABLE=$(python "$HERE/gridinfo.py" --select "${SELECT[@]}" "${TODO_FLAG[@]+"${TODO_FLAG[@]}"}" --tsv)
{
  IFS= read -r _header
  while IFS= read -r line; do
    [[ -n "$line" ]] && ROWS+=("$line")
  done
} <<<"$ROW_TABLE"
if [[ ${#ROWS[@]} -eq 0 ]]; then
  echo "nothing to submit: every selected row is done, running or pending."
  echo "  FORCE=1 to resubmit anyway;  python scripts/slurm/gridinfo.py  to see why."
  exit 0
fi

# Group rows into size classes so a 96G row does not force every row to 96G,
# and a 64G row does not get 8h when it needs 12.
KEYS=()
PAIRS=()
for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r idx _block _run_id arm kw n_atoms _rest <<<"$row"
  size_for "$arm" "$kw" "$n_atoms"
  KEYS+=("${MEM}|${TIME}")
  PAIRS+=("${MEM}|${TIME}"$'\t'"$idx")
done
CLASSES=()
while IFS= read -r line; do
  [[ -n "$line" ]] && CLASSES+=("$line")
done < <(printf '%s\n' "${KEYS[@]}" | sort -u)

# -------------------------------------------------------------------- submit

DEP_ARGS=()
if [[ -n "${DEPEND:-}" ]]; then
  while IFS= read -r line; do
    [[ -n "$line" ]] && DEP_ARGS+=("$line")
  done < <(dep_args "$DEPEND" afterok | tr ' ' '\n')
fi

read -r -a COMMON <<<"$(sbatch_common)"
IDS=()
for class in "${CLASSES[@]}"; do
  MEM="${class%%|*}"; TIME="${class##*|}"
  INDICES=$(printf '%s\n' "${PAIRS[@]}" | awk -F'\t' -v c="$class" '$1==c {print $2}' | sort -n | tr '\n' ',' | sed 's/,$//')
  ARRAY=$(python - "$INDICES" <<'PY'
import sys
sys.path.insert(0, "scripts/slurm")
from gridinfo import compress
print(compress(sorted(int(x) for x in sys.argv[1].split(",") if x)))
PY
)
  N=$(tr ',' '\n' <<<"$INDICES" | grep -c .)

  CMD=(sbatch --parsable
       "${COMMON[@]+"${COMMON[@]}"}"
       "${DEP_ARGS[@]+"${DEP_ARGS[@]}"}"
       --array="${ARRAY}%${STSAE_THROTTLE}"
       --partition="$STSAE_PARTITION"
       --constraint="$STSAE_CONSTRAINT"
       --mem="$MEM"
       --time="$TIME"
       --job-name="stsae-train"
       -o "$LOGS/%x-%A_%a.out"
       "$HERE/10_train.sbatch")

  echo "-- ${N} row(s)  array=${ARRAY}  mem=${MEM}  time=${TIME}  part=${STSAE_PARTITION}"
  if [[ -n "${PRINT_ONLY:-}" ]]; then
    printf '   %q ' "${CMD[@]}"; echo
    continue
  fi
  J=$(STSAE_MAX_STEPS="${STSAE_MAX_STEPS:-}" "${CMD[@]}")
  echo "   job $J"
  IDS+=("$J")
done

[[ -n "${PRINT_ONLY:-}" ]] && exit 0

# ------------------------------------------------------- optional eval chain

if [[ -n "${CHAIN_EVAL:-}" && ${#IDS[@]} -gt 0 ]]; then
  DEP=$(IFS=:; echo "${IDS[*]}")
  EV_LOGS="$(log_dir eval)"
  # afterany, not afterok: one preempted row that never requeues should not
  # cost us the eval of the other thirty-six.
  EV=$(sbatch --parsable "${COMMON[@]+"${COMMON[@]}"}" --dependency="afterany:$DEP" --kill-on-invalid-dep=yes \
       --partition="$STSAE_PARTITION_SAFE" --job-name="stsae-eval" \
       -o "$EV_LOGS/%x-%j.out" "$HERE/20_eval_core.sbatch")
  echo "-- eval: $EV (after all ${#IDS[@]} training job(s))"
  TB=$(sbatch --parsable "${COMMON[@]+"${COMMON[@]}"}" --dependency="afterok:$EV" --kill-on-invalid-dep=yes \
       --partition="$STSAE_PARTITION_CPU" --job-name="stsae-tables" \
       -o "$EV_LOGS/%x-%j.out" "$HERE/30_tables.sbatch")
  echo "-- tables: $TB (after $EV)"
  # Scratch is purged on a schedule; this is what survives it (#54).
  SY=$(sbatch --parsable "${COMMON[@]+"${COMMON[@]}"}" --dependency="afterok:$TB" --kill-on-invalid-dep=yes \
       --partition="$STSAE_PARTITION_CPU" --job-name="stsae-sync" \
       -o "$EV_LOGS/%x-%j.out" "$HERE/35_sync.sbatch")
  echo "-- sync: $SY (after $TB)"
fi

echo
echo "Submitted ${#IDS[@]} array job(s)."
echo "  progress:  python scripts/slurm/gridinfo.py"
echo "  logs:      tail -f $LOGS/stsae-train-*.out"
echo "  cancel:    scancel --name=stsae-train"
