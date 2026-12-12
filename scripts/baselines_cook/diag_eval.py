"""E1/E2 on a finished Conv run (read-only; writes one JSON).  E1: threshold vs training-style BatchTopK inference.  E2: FVE with one decoder tap zeroed, and with all tau>=1 taps zeroed."""
import json, sys, torch
from pathlib import Path
from stsae.eval.core import load_run, fve
from stsae.positions import g_region
from stsae.data.activations import CachedShardLoader
results, acts, run, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
dev = "cuda"
model, cfg = load_run(results / run, device=dev)
kw = model.cfg.kernel_width; k_max = int(getattr(model.cfg, "k_max", 8))
it = iter(CachedShardLoader(acts, batch_size=16, device=dev, dtype=torch.float32, seed=1234))
acc = {}
def add(k, v): acc.setdefault(k, []).append(v)
W0 = model.W_dec.data.clone()
with torch.no_grad():
    for _ in range(64):
        x = next(it).float(); g = g_region(x.shape[1], k_max)
        z_thr = model.encode(x, use_threshold=True); z_btk = model.encode(x, use_threshold=False)
        add("fve_threshold", fve(x[:, g], model.decode(z_thr)[:, g])); add("fve_batchtopk_train_style", fve(x[:, g], model.decode(z_btk)[:, g]))
        for tau in range(kw):                                   # leave-one-tap-out on the decoder
            model.W_dec.data.copy_(W0); model.W_dec.data[:, :, tau] = 0
            add(f"fve_zero_tap{tau}", fve(x[:, g], model.decode(z_thr)[:, g]))
        model.W_dec.data.copy_(W0); model.W_dec.data[:, :, 1:] = 0
        add("fve_only_tap0", fve(x[:, g], model.decode(z_thr)[:, g]))
        model.W_dec.data.copy_(W0)
res = {k: sum(v) / len(v) for k, v in acc.items()}
res["tap_energy"] = [float(W0[:, :, t].pow(2).sum() / W0.pow(2).sum()) for t in range(kw)]
out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
