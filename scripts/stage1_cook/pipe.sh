# Pipeline selector. Usage: PIPE=B (default, deduped, Persistent-SAEs-aligned) or PIPE=A (non-deduped).
# Source AFTER env.sh. Defines the names every real-run script uses.
PIPE="${PIPE:-B}"
if [ "$PIPE" = "B" ]; then
  FREEZE_ID="v1_20261109_dd"; FREEZE_FILE="configs/stage1/FREEZE.deduped.yaml"
  MODEL_NAME="$MODEL_B_NAME"; MODEL_REV="$MODEL_B_REV"; ACTS_ROOT="runs/acts_dd"; RUNS_ROOT="runs_dd"
elif [ "$PIPE" = "A" ]; then
  FREEZE_ID="v1_20261109"; FREEZE_FILE="configs/stage1/FREEZE.yaml"
  MODEL_NAME="$MODEL_A_NAME"; MODEL_REV="$MODEL_A_REV"; ACTS_ROOT="runs/acts"; RUNS_ROOT="runs"
else echo "PIPE must be A or B"; exit 2; fi
export PIPE FREEZE_ID FREEZE_FILE MODEL_NAME MODEL_REV ACTS_ROOT RUNS_ROOT
# Fatal preflight shared by real-run jobs: real git checkout, clean src/configs, locked freeze file.
preflight_git() {
  git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "FATAL: not a git checkout"; exit 3; }
  [ -z "$(git status --porcelain src configs)" ] || { echo "FATAL: src/configs dirty"; git status --porcelain src configs; exit 3; }
  [ -f "$FREEZE_FILE" ] || { echo "FATAL: $FREEZE_FILE missing (freeze not locked)"; exit 3; }
  echo "git_head=$(git rev-parse HEAD) pipe=$PIPE freeze=$FREEZE_FILE node=$(hostname) $(lscpu | grep 'Model name' | sed 's/  */ /g')"
}
