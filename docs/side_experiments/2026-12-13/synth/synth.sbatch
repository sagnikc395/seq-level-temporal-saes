#!/bin/bash
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --job-name=synth
#SBATCH --output=synth-%x-%j.out
. /etc/profile
source $HOME/stsae_base/scripts/env.sh
cd $HOME/stsae_base/synth
python synth.py "$1"
