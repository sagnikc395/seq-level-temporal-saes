#!/usr/bin/env bash
# Submit the Pythia-160M layer-8 cache and smoke jobs from the COOK login node.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/stage1_cook/run_stage3.sh [all|cache|smoke]
  all    Build or resume the cache, then run smoke after it succeeds (default).
  cache  Build or resume the cache only.
  smoke  Verify an existing full cache and run the GPU smoke test.

Set PILE_REVISION to the pinned Pile commit and STSAE_ACTS to the cache path.
Set TEXT to the staged Pile JSONL for all/cache and STSAE_RESULTS for all/smoke.
Relative paths are resolved from the repository root.
EOF
}

mode=${1:-all}
case "$mode" in
  -h|--help) usage; exit 0 ;;
  all|cache|smoke) ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  usage >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${STSAE_ACTS:?set the full Stage 3 cache path}"
: "${PILE_REVISION:?set the pinned Pile snapshot commit}"
if [[ ! "$PILE_REVISION" =~ ^[0-9a-f]{40}$ ]]; then
  echo "PILE_REVISION must be a 40-character lowercase commit SHA." >&2
  exit 2
fi
if [[ "$mode" != smoke ]]; then
  : "${TEXT:?set the path to the staged Pile train JSONL}"
  if [[ ! -f "$TEXT" || ! -r "$TEXT" || ! -s "$TEXT" ]]; then
    echo "Missing, unreadable or empty Pile JSONL: $TEXT" >&2
    exit 2
  fi
  if [[ -f "$STSAE_ACTS/manifest.json" ]]; then
    echo "A cache manifest already exists in $STSAE_ACTS. Use smoke to verify and reuse it." >&2
    exit 2
  fi
fi
if [[ "$mode" != cache ]]; then
  : "${STSAE_RESULTS:?set the Stage 3 results path}"
fi
if [[ "$mode" == smoke && ! -r "$STSAE_ACTS/meta.json" ]]; then
  echo "Missing cache metadata: $STSAE_ACTS/meta.json" >&2
  exit 2
fi

export STSAE_ACTS PILE_REVISION TEXT STSAE_RESULTS
mkdir -p logs
job=scripts/stage1_cook/stage3.sbatch
set --
if [[ "$mode" != smoke ]]; then
  submitted=$(sbatch --parsable --export=ALL "$job" cache)
  cache_id=${submitted%%;*}
  echo "Cache job $cache_id · logs/stage3-$cache_id.out"
  set -- --dependency="afterok:$cache_id" --kill-on-invalid-dep=yes
fi
if [[ "$mode" != cache ]]; then
  submitted=$(sbatch --parsable --export=ALL "$@" "$job" smoke)
  smoke_id=${submitted%%;*}
  echo "Smoke job $smoke_id · logs/stage3-$smoke_id.out"
  echo "Smoke results · $STSAE_RESULTS/smoke/$smoke_id"
fi
