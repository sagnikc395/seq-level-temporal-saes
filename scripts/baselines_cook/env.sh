# Shared environment for the baseline runs (source me).  Nothing here edits the repo.
. /etc/profile 2>/dev/null || true
module load llm-r580/2026.09
source $HOME/venvs/cs684/bin/activate
export B=$HOME/stsae_base
export PYTHONPATH=$B/repo/src
export ACTS=$B/acts525M
export RESULTS=$B/results
export MODEL_REV=50f5173d932e8e61f858120bcb800b97af589f46
export DS_REV=3be90335b66f24456a5d6659d9c8d208c0357119
export EXCL=cook033,cook034,cook037
export TOKENIZERS_PARALLELISM=false
mkdir -p $B/logs $B/status $RESULTS
