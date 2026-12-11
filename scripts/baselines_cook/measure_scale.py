"""Measure c = sqrt(d)/E||h_p||, p>=1, over a random sample of windows from EVERY shard, and the spread of 16-window batch means."""
import json, math, random, sys
from pathlib import Path
import numpy as np, torch
from safetensors import safe_open

root = Path(sys.argv[1]); per = int(sys.argv[2]); rng = random.Random(0)
shards = sorted(root.glob("shard_*.safetensors"))
win_means, by_shard = [], []
for p in shards:
    with safe_open(str(p), "pt") as f:
        sl = f.get_slice("acts"); n = sl.get_shape()[0]
        idx = sorted(rng.sample(range(n), min(per, n)))
        ms = []
        for i in idx:
            h = sl[i:i + 1].float()[0]                       # [L, d]
            ms.append(float(h[1:].norm(dim=-1).mean()))
        win_means += ms; by_shard.append(float(np.mean(ms)))
w = np.array(win_means); d = json.load(open(root / "meta.json"))["d_model"]
c = math.sqrt(d) / w.mean()
b = np.array([w[i:i+16].mean() for i in range(0, len(w) - 15, 16)])      # shuffled-ish 16-window batches
rel = np.abs(c * b - math.sqrt(d)) / math.sqrt(d)
sh = np.array(by_shard)
print(json.dumps({"n_windows": len(w), "mean_norm": w.mean(), "c_global": c, "meta_scale": json.load(open(root / "meta.json"))["scale"],
  "window_mean_norm_std": w.std(), "batch16_rel_err_p50_p95_max": [float(np.percentile(rel, 50)), float(np.percentile(rel, 95)), float(rel.max())],
  "frac_batches_over_2pct": float((rel > 0.02).mean()),
  "shard_mean_norm_first16_vs_rest": [float(sh[:32].mean()), float(sh[32:].mean())]}, indent=1))
