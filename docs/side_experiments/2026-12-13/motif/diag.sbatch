#!/bin/bash
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=motifdiag
#SBATCH --output=diag-%j.out
. /etc/profile
source $HOME/stsae_base/scripts/env.sh
cd $HOME/stsae_base/motif
python diag.py
