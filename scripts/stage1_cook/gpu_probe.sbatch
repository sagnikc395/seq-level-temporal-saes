#!/bin/bash
# GPU health probe: run with --nodelist=<node>. Requests all 4 GPUs (one task), tests each device
# with a small matmul, prints model + OK/ERROR per device. Read-only; writes only the log.
#SBATCH --job-name=s1-probe
#SBATCH --partition=gtx
#SBATCH --gres=gpu:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=logs/probe-%N-%j.out
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
echo "host=$(hostname)"
nvidia-smi -L 2>&1
python - <<'PY'
import torch
n = torch.cuda.device_count()
print("device_count", n)
for i in range(n):
    try:
        name = torch.cuda.get_device_name(i)
        x = torch.randn(1024, 1024, device=f"cuda:{i}")
        y = (x @ x).sum().item()
        torch.cuda.synchronize(i)
        print(f"cuda:{i} {name} OK mem={torch.cuda.get_device_properties(i).total_memory>>20}MiB")
    except Exception as e:
        print(f"cuda:{i} ERROR {type(e).__name__}: {str(e)[:120]}")
PY
