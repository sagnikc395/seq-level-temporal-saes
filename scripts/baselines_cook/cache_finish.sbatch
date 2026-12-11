#!/bin/bash
#SBATCH --job-name=bt-manifest
#SBATCH --partition=gtx
#SBATCH --gres=gpu:0
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --output=/nfs/cook-home/dparpani/stsae_base/logs/manifest-%j.out
set -eo pipefail
source $HOME/stsae_base/scripts/env.sh
cd $B/repo
python -m stsae.data.activations --manifest $ACTS
python -m stsae.data.activations --verify $ACTS
python -c "import json;m=json.load(open('$ACTS/meta.json'));print({k:m[k] for k in ('model_name','model_revision','layer','scale','n_tokens','n_shards','dataset_revision')})"
touch $B/status/cache.done
