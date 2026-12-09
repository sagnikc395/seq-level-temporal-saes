#!/usr/bin/env bash
# Copy the compact part of every run directory off scratch (#54).
#
#   bash scripts/sync_results.sh                        # $STSAE_RESULTS -> $STSAE_DURABLE
#   bash scripts/sync_results.sh --results DIR --durable DIR
#   bash scripts/sync_results.sh --dry-run              # say what would copy, touch nothing
#
# /work is purged on a schedule, and PLAN.md 8 promises every table is
# regenerable from results/ -- so the three frozen files have to outlive the
# purge. ckpt/ deliberately does not travel: it is large and reproducible from
# config.yaml plus the cache.
#
# A run missing any frozen file is REPORTED AND SKIPPED, never copied as a
# partial run: a half-copied directory reads as a complete one later, and
# `load_run` would fail at writeup time instead of here. One or more skipped
# runs makes this exit 1, so a chained slurm job fails visibly.
set -euo pipefail

FROZEN=(config.yaml metrics.json dictionary.safetensors)

RESULTS="${STSAE_RESULTS:-}"
DURABLE="${STSAE_DURABLE:-}"
DRY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --results) RESULTS="$2"; shift 2 ;;
    --durable) DURABLE="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "!! unknown argument $1" >&2; exit 2 ;;
  esac
done

[[ -n "$RESULTS" ]] || { echo "!! set STSAE_RESULTS or pass --results" >&2; exit 2; }
[[ -n "$DURABLE" ]] || { echo "!! set STSAE_DURABLE or pass --durable (env.sh)" >&2; exit 2; }
[[ -d "$RESULTS" ]] || { echo "!! no results dir at $RESULTS" >&2; exit 2; }

echo "== sync $RESULTS -> $DURABLE$( ((DRY)) && echo ' (dry run)')"
copied=0
skipped=0

for run in "$RESULTS"/*/; do
  run_id="$(basename "$run")"
  # stage CSVs are committed to git, not synced as runs.
  [[ "$run_id" =~ ^stage[0-9]+$ ]] && continue

  missing=()
  for f in "${FROZEN[@]}"; do
    [[ -f "$run/$f" ]] || missing+=("$f")
  done
  if (( ${#missing[@]} )); then
    echo "!! $run_id: incomplete, not copied -- missing ${missing[*]}" >&2
    skipped=$((skipped + 1))
    continue
  fi

  if (( DRY )); then
    echo "-- $run_id: would copy ${FROZEN[*]}"
  else
    mkdir -p "$DURABLE/$run_id"
    for f in "${FROZEN[@]}"; do
      cp -p "$run/$f" "$DURABLE/$run_id/$f"
    done
    echo "-- $run_id: copied ${FROZEN[*]}"
  fi
  copied=$((copied + 1))
done

echo "== $copied run(s) copied, $skipped skipped"
if (( skipped )); then
  echo "!! $skipped incomplete run(s); nothing partial was copied" >&2
  exit 1
fi
