#!/bin/bash
#SBATCH --job-name=bt-gates
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/cook-home/dparpani/stsae_base/logs/gates-%j.out
# Standing gates at the exact revision (main + the two COOK patches) that trains the baselines.
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
pip install -q pytest 2>&1 | tail -1 || true
cd $B/repo
python scripts/make_fixture.py --synthetic
python -m pytest -q tests/test_causality.py tests/test_k1_identity.py 2>&1 | tail -15
touch $B/status/gates.done
