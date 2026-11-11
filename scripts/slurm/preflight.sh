#!/usr/bin/env bash
# Everything that should be true before the grid burns ~90 A100-hours.
# Run from a Unity LOGIN node, after `source env.sh`:
#
#   bash scripts/slurm/preflight.sh            # check, print a verdict
#   SKIP_GATES=1 bash scripts/slurm/preflight.sh
#
# FATAL stops a submit; WARN does not.  The split matters: a missing activation
# cache means every array task fails in the same way thirty seconds in, while a
# missing smoke run only means nobody has looked yet.
#
# scripts/slurm/train_grid.sh calls this by default, so the usual way to see it
# is as the first lines of that launcher's output.
set -uo pipefail

cd "${STSAE_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# shellcheck source=_ladder.sh
source "$(dirname "${BASH_SOURCE[0]}")/_ladder.sh"

FATAL=0
WARN=0
fatal() { echo "FATAL  $*" >&2; FATAL=$((FATAL + 1)); }
warn()  { echo "warn   $*" >&2; WARN=$((WARN + 1)); }
ok()    { echo "ok     $*"; }

echo "== preflight  ($(date))"

# ---------------------------------------------------------------- environment

if [[ -z "${STSAE_ROOT:-}" ]]; then
  fatal "STSAE_ROOT unset -- run  source env.sh  first"
else
  ok "STSAE_ROOT=$STSAE_ROOT"
fi
if [[ "${STSAE_PI:-pi_CHANGEME}" == "pi_CHANGEME" ]]; then
  fatal "STSAE_PI is still pi_CHANGEME -- edit env.sh with your real PI group"
fi
if [[ -z "${STSAE_ACCOUNT:-}" || "$STSAE_ACCOUNT" == "pi_CHANGEME" ]]; then
  warn "no slurm account resolved; submitting without -A. If Unity rejects the job, set STSAE_ACCOUNT."
fi
command -v sbatch >/dev/null 2>&1 || fatal "no sbatch on PATH -- this is a login-node script"

PY="$(command -v python || true)"
[[ -n "$PY" ]] || fatal "no python on PATH -- env.sh should have activated the shared venv"
if [[ -n "$PY" ]] && ! python -c "import stsae, torch, yaml, safetensors" 2>/dev/null; then
  fatal "cannot import stsae/torch/yaml/safetensors -- the shared venv is incomplete (sbatch scripts/slurm/uv_sync.sbatch)"
else
  [[ -n "$PY" ]] && ok "python=$(python -V 2>&1), stsae importable"
fi

# --------------------------------------------------------------- the cache
#
# The one check worth being strict about: 36 array tasks all reading the same
# shards will all fail the same way, half an hour into the queue.

ACTS="${STSAE_ACTS:-}"
if [[ -z "$ACTS" || ! -d "$ACTS" ]]; then
  fatal "activation cache $ACTS missing -- sbatch scripts/slurm/00_cache_acts.sbatch"
elif [[ ! -f "$ACTS/meta.json" ]]; then
  fatal "$ACTS/meta.json missing: task 0 of the cache array did not finish (only it writes meta)"
else
  python - "$ACTS" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
meta = json.loads((root / "meta.json").read_text())
have = len(list(root.glob("shard_*.safetensors")))
want = meta["n_shards"]
print(f"ok     cache {root.name}: {meta['model_name']} L{meta['layer']} "
      f"d={meta['d_model']} L={meta['window_len']} scale={meta['scale']:.4f}")
if have < want:
    print(f"FATAL  only {have}/{want} shards present -- the cache array did not finish", file=sys.stderr)
    sys.exit(3)
if have > want:
    print(f"warn   {have} shards but meta says {want} -- stale files from an earlier run?", file=sys.stderr)
    sys.exit(2)
print(f"ok     {have}/{want} shards")
if not 0.1 < meta["scale"] < 10:
    print(f"warn   scale={meta['scale']} looks wrong (expected ~O(1) for E||x||=sqrt(d))", file=sys.stderr)
    sys.exit(2)
PY
  case $? in
    0) ;;
    2) WARN=$((WARN + 1)) ;;
    *) FATAL=$((FATAL + 1)) ;;
  esac
fi

# ------------------------------------------------------------- the two gates
#
# Both are CPU-only and take seconds. They are standing gates (PLAN.md 8), so
# running them here costs nothing and catches the case where someone pushed a
# change to models/ between the last test run and the grid submit.

if [[ -n "${SKIP_GATES:-}" ]]; then
  warn "gates skipped (SKIP_GATES set)"
elif ! python -c "import pytest" 2>/dev/null; then
  warn "pytest not installed in the shared venv -- the two standing gates were not run"
else
  for gate in tests/test_causality.py tests/test_k1_identity.py; do
    if python -m pytest -q "$gate" >/tmp/stsae_gate_$$.log 2>&1; then
      ok "gate $gate"
    else
      fatal "gate $gate FAILED -- see /tmp/stsae_gate_$$.log (a gate is never weakened to pass)"
    fi
  done
fi

# ----------------------------------------------------------------- the smoke
#
# Not fatal: you may be deliberately re-running after a config change. But the
# grid is ~90 A100-hours and the smoke run is ten minutes, so it is loud.

SMOKE="${STSAE_RESULTS:-results}/smoke"
if [[ -d "$SMOKE" ]]; then
  python - "$SMOKE" <<'PY'
import json, sys
from pathlib import Path
best = None
for p in Path(sys.argv[1]).glob("*/metrics.json"):
    m = json.loads(p.read_text())
    if isinstance(m.get("fve"), (int, float)):
        best = m["fve"] if best is None else max(best, m["fve"])
if best is None:
    print("warn   smoke dir exists but no run recorded an fve", file=sys.stderr); sys.exit(2)
if best <= 0.5:
    print(f"warn   smoke FVE={best:.3f} does NOT clear the 0.5 gate -- fix that before the grid", file=sys.stderr)
    sys.exit(2)
print(f"ok     smoke FVE={best:.3f} > 0.5")
PY
  [[ $? -ne 0 ]] && WARN=$((WARN + 1))
else
  warn "no smoke run under $SMOKE -- sbatch scripts/slurm/90_smoke.sbatch (FVE must exceed 0.5)"
fi

# ------------------------------------------------------------------- storage

if [[ -n "${STSAE_ROOT:-}" ]] && command -v df >/dev/null 2>&1; then
  AVAIL=$(df -BG --output=avail "$STSAE_ROOT" 2>/dev/null | tail -1 | tr -dc '0-9')
  if [[ -n "$AVAIL" ]]; then
    if (( AVAIL < 50 )); then
      warn "only ${AVAIL}G free on $STSAE_ROOT -- checkpoints and results need headroom"
    else
      ok "${AVAIL}G free on $STSAE_ROOT"
    fi
  fi
fi
[[ -w "${STSAE_RESULTS:-results}" ]] || warn "results dir ${STSAE_RESULTS:-results} is not writable"

echo
echo "== $FATAL fatal, $WARN warning(s)"
exit $(( FATAL > 0 ? 1 : 0 ))
