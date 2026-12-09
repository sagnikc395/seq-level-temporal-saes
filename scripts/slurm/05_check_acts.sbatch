#!/bin/bash
#SBATCH --job-name=stsae-check-acts
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/cache/%x-%j.out
#
# Verify the activation cache before ~90 A100-hours read from it.
#   mkdir -p logs/cache && sbatch scripts/slurm/05_check_acts.sbatch
#   STSAE_CACHE_TOKENS=50000000 sbatch scripts/slurm/05_check_acts.sbatch   # the 50M cache
#
# 1. manifest.json (size + sha256 per shard, provenance, command line), then the
#    #3/#45 gate: every shard matches the manifest, the pinned dataset and model
#    revisions are commit shas, mean norm vs the fixture. Compute nodes have no
#    outbound internet, so re-resolving the two shas against the Hub is skipped
#    here; run the same command from a login node to check them (#45).
# 2. a sampled scan for NaN / wrong layer -> $STSAE_RESULTS/ACTS_CHECK.md,
#    which scripts/slurm/preflight.sh reads.
# CPU only -- this is safetensors I/O and hashing, not compute.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm/_setup.sh"
stsae_activate
cd "$STSAE_REPO"
TOKENS=${STSAE_CACHE_TOKENS:-150000000}
ACTS="$STSAE_ACTS_ROOT/pythia160m-L8-$((TOKENS / 1000000))M"
echo "node=$(hostname) acts=$ACTS"

python -m stsae.data.activations --manifest "$ACTS"
python -m stsae.data.activations --verify "$ACTS" --no-resolve

python - "$ACTS" "$STSAE_RESULTS" <<'PY'
import json, os, sys
from pathlib import Path

import torch
from safetensors.torch import load_file

root, results = Path(sys.argv[1]), Path(sys.argv[2])
meta = json.loads((root / "meta.json").read_text())
shards = sorted(root.glob("shard_*.safetensors"))

# The shard COUNT is checked exactly; the contents are sampled, because the
# full cache is ~230 GB and reading all of it would cost more than the check is
# worth. STSAE_CHECK_ALL=1 reads every shard.
scanned = shards
if not os.environ.get("STSAE_CHECK_ALL") and len(shards) > 24:
    step = len(shards) // 24
    scanned = shards[::step][:24]
print(f"scanning {len(scanned)}/{len(shards)} shards "
      f"({'all' if len(scanned) == len(shards) else 'sampled; STSAE_CHECK_ALL=1 for all'})")

rows, bad = [], []
n_windows = 0
norm_sum = 0.0
norm_n = 0
for i, path in enumerate(scanned):
    acts = load_file(str(path))["acts"]
    n, L, d = acts.shape
    n_windows += n
    f = acts.float()
    nan = bool(torch.isnan(f).any() or torch.isinf(f).any())
    # Sample the norm rather than reducing 230 GB: position 0 is the attention
    # sink and should be ~10x the rest. If it is not, the layer index is wrong.
    norms = f.norm(dim=-1)
    sink = float(norms[:, 0].mean())
    body = float(norms[:, 1:].mean())
    norm_sum += float(norms.sum()); norm_n += n * L  # all positions: matches cache_activations
    status = "OK"
    if nan:
        status = "NAN"; bad.append(f"{path.name}: NaN/Inf")
    elif (L, d) != (meta["window_len"], meta["d_model"]):
        status = "SHAPE"; bad.append(f"{path.name}: {(L, d)} != {(meta['window_len'], meta['d_model'])}")
    elif body == 0:
        status = "ZERO"; bad.append(f"{path.name}: all-zero activations")
    rows.append((path.name, n, L, d, sink, body, sink / max(body, 1e-9), status))

mean_body = norm_sum / max(norm_n, 1)
implied = (meta["d_model"] ** 0.5) / max(mean_body, 1e-9)

out = ["# Activation cache check", "",
       f"- root: `{root}`",
       f"- model: {meta['model_name']} layer {meta['layer']}",
       f"- shards: {len(shards)} / {meta['n_shards']} present, {len(scanned)} scanned",
       f"- windows in scanned shards: {n_windows}"
       f" (cache total ~{meta['n_windows'] * meta['window_len'] / 1e6:.0f}M tokens)",
       f"- stored scale: {meta['scale']:.6f}   recomputed from shards: {implied:.6f}",
       "",
       "| shard | n | L | d | sink norm | body norm | ratio | status |",
       "|---|---|---|---|---|---|---|---|"]
for name, n, L, d, sink, body, ratio, status in rows:
    out.append(f"| {name} | {n} | {L} | {d} | {sink:.1f} | {body:.1f} | {ratio:.1f}x | {status} |")

verdict = "OK" if not bad and len(shards) == meta["n_shards"] else "PROBLEMS"
out += ["", f"**Verdict: {verdict}**"]
if bad:
    out += ["", "Problems:", ""] + [f"- {b}" for b in bad]
if len(shards) != meta["n_shards"]:
    out += [f"- only {len(shards)}/{meta['n_shards']} shards present"]
if abs(implied - meta["scale"]) / max(meta["scale"], 1e-9) > 0.1:
    out += ["- stored scale is >10% off the value recomputed from the shards"]

results.mkdir(parents=True, exist_ok=True)
(results / "ACTS_CHECK.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
sys.exit(0 if verdict == "OK" else 3)
PY
