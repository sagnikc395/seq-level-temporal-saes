# Shared Unity sizing + submit helpers.  Sourced by the launchers in this
# directory so partitions, constraints, accounts and per-row resources live in
# ONE place instead of being copied across five sbatch headers.
#
# Nothing here submits anything; it only sets variables.
#
#   source scripts/slurm/_ladder.sh
#
# UNITY SPECIFICS THAT ARE GUESSES -- check once on day 1 and override in the
# environment (or in env.sh) if they are wrong:
#   partitions   sinfo -o "%20P %10l %10D %N" | sort -u
#   constraints  sinfo -o "%20N %40f" | sort -u
#   your account sacctmgr show assoc user=$USER format=account,partition
#
# Every knob below is `${VAR:-default}`, so one-off overrides never need an edit:
#   STSAE_PARTITION=gpu STSAE_TIME=12:00:00 bash scripts/slurm/train_grid.sh headline

# --------------------------------------------------------------- where it runs

# gpu-preempt is cheap and plentiful but jobs get killed; every training job is
# submitted --requeue and resume is the default path, so that is the default.
# Use `gpu` for anything that is not safely resumable (cache_acts, eval).
STSAE_PARTITION="${STSAE_PARTITION:-gpu-preempt}"
STSAE_PARTITION_SAFE="${STSAE_PARTITION_SAFE:-gpu}"
STSAE_PARTITION_CPU="${STSAE_PARTITION_CPU:-cpu}"

# Pythia-160M at d=768 fits anywhere; the constraint is about speed, not memory.
STSAE_CONSTRAINT="${STSAE_CONSTRAINT:-a100|vram40}"

# Unity bills to a PI account. SBATCH directives cannot expand variables, which
# is the main reason the launchers exist: they pass -A at submit time.
STSAE_ACCOUNT="${STSAE_ACCOUNT:-${STSAE_PI:-}}"

# Max concurrent array tasks. Low enough to stay a good citizen on a shared
# allocation, high enough that the 36-row grid finishes in a day.
STSAE_THROTTLE="${STSAE_THROTTLE:-8}"

# --------------------------------------------------------------------- logging
#
# slurm needs the -o directory to EXIST AT SUBMISSION TIME. If it does not, the
# output silently lands in ./slurm-<jobid>.out in the repo root instead, which
# is how you end up with 36 stray files and no idea which row failed. Every
# launcher mkdir -p's its log dir before calling sbatch.

STSAE_LOGS="${STSAE_LOGS:-logs}"

log_dir() {  # log_dir <stage> -> echoes the dir, having created it
  local d="${STSAE_LOGS}/$1"
  mkdir -p "$d"
  echo "$d"
}

# ------------------------------------------------------------- per-row sizing
#
# These are ESTIMATES, not measurements. The first real grid should be watched
# with `seff` and the numbers corrected here once -- not worked around with
# per-submission overrides.
#
# What actually drives cost:
#   time  ~ total_tokens (150M everywhere) and the K=1..8 conv kernel; the
#          activation shard read off /work dominates early steps.
#   mem   ~ shuffle_buffer (4096 windows x 256 x 768 bf16 ~ 1.6 GB) + the
#          dictionary. Every conv row is param_matched, which keeps 2*M*K*d
#          constant, so the baselines (M=16384 at K=1) set the ceiling.
#
# size_for <arm> <K> <M> <block> -> sets MEM / TIME / GRES

size_for() {
  local arm="$1" kw="$2" n_atoms="$3" block="${4:-}"
  MEM=64G
  TIME=08:00:00
  GRES="${STSAE_GRES:-gpu:1}"

  # A row with a dictionary bigger than the param-matched budget allows (an
  # appended M=16384 row at K>1) is the only place memory is a real question.
  if [[ "$n_atoms" -gt 8192 && "$kw" -gt 1 ]]; then
    MEM=96G
    TIME=12:00:00
  fi

  # T-SAE adds an InfoNCE term over a 64-negative sample per position on top of
  # the same dense forward pass.
  if [[ "$arm" == "tsae" ]]; then
    TIME=10:00:00
  fi

  # The pareto block sweeps k down to 1; those rows are not cheaper in wall
  # clock (same token budget) but they are the ones most likely to be requeued,
  # since they are submitted last.
  case "$block" in
    conv_pareto) TIME="${TIME}" ;;
  esac

  MEM="${STSAE_MEM:-$MEM}"
  TIME="${STSAE_TIME:-$TIME}"
}

# ------------------------------------------------------------ submit plumbing

# Common sbatch arguments every job in this project wants.
# Usage:  sbatch $(sbatch_common) --job-name=... script.sbatch
sbatch_common() {
  local args=()
  [[ -n "${STSAE_ACCOUNT:-}" && "$STSAE_ACCOUNT" != "pi_CHANGEME" ]] && args+=(--account="$STSAE_ACCOUNT")
  [[ -n "${STSAE_QOS:-}" ]] && args+=(--qos="$STSAE_QOS")
  printf '%s ' "${args[@]+"${args[@]}"}"
}

# dep_args <jobid-or-empty> [afterok|afterany] -> dependency flags, or nothing.
# --kill-on-invalid-dep stops a job sitting in the queue forever after the thing
# it waited on failed.
dep_args() {
  local jid="${1:-}" kind="${2:-afterok}"
  [[ -z "$jid" ]] && return 0
  printf '%s ' --dependency="${kind}:${jid}" --kill-on-invalid-dep=yes
}

# require_env -- the checks every launcher needs before it submits anything.
require_env() {
  local bad=0
  if [[ -z "${STSAE_ROOT:-}" ]]; then
    echo "!! STSAE_ROOT unset -- run  source env.sh  first" >&2; bad=1
  fi
  if [[ "${STSAE_PI:-pi_CHANGEME}" == "pi_CHANGEME" ]]; then
    echo "!! STSAE_PI is still pi_CHANGEME -- edit env.sh (line 7) with your real PI group" >&2; bad=1
  fi
  if ! command -v sbatch >/dev/null 2>&1; then
    echo "!! no sbatch on PATH -- this script runs on a Unity LOGIN node" >&2; bad=1
  fi
  return $bad
}
