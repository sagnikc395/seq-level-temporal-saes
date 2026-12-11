"""FVE under the Persistent-SAE (pooled) and T-SAE (per-context, 127-token) conventions. Diagnostic only."""
import json, sys, torch
from pathlib import Path
from stsae.eval.core import load_run
from stsae.data.activations import CachedShardLoader

results, n_batches = Path(sys.argv[1]), int(sys.argv[2])
jobs = [a.split("@") for a in sys.argv[3:]]            # run@acts_root
dev = "cuda"; out = {}
def pooled(x, r):                                        # sum_i Var(resid_i) / sum_i Var(x_i), variances over all tokens
    xs, rs = x.reshape(-1, x.shape[-1]).double(), r.reshape(-1, x.shape[-1]).double()
    return float(rs.var(0).sum() / xs.var(0).sum())
for run, acts in jobs:
    model, cfg = load_run(results / run, device=dev)
    loader = iter(CachedShardLoader(acts, batch_size=16, device=dev, dtype=torch.float32, seed=1234))
    names = ["pooled_all", "pooled_prefix127", "pooled_G", "tsae_per_ctx_prefix127", "tsae_per_ctx_all", "tsae_per_ctx_G"]
    ratios = {n: [] for n in names}; px = {n: [] for n in names}
    with torch.no_grad():
        for _ in range(n_batches):
            x = next(loader).float(); xh = model.decode(model.encode(x, use_threshold=True)); r = x - xh
            ratios["pooled_all"].append(pooled(x, r)); ratios["pooled_prefix127"].append(pooled(x[:, :127], r[:, :127])); ratios["pooled_G"].append(pooled(x[:, 14:], r[:, 14:]))
            for name, sl in (("tsae_per_ctx_prefix127", slice(0, 127)), ("tsae_per_ctx_all", slice(0, None)), ("tsae_per_ctx_G", slice(14, None))):
                xs, rs = x[:, sl], r[:, sl]                                      # [B, T, d]: variance over tokens within each context
                ratios[name].append(float((rs.var(1).sum(-1) / xs.var(1).sum(-1)).mean()))   # per-context ratio, averaged
    out[run] = {n: 1 - sum(v) / len(v) for n, v in ratios.items()}
    print(run, {k: round(v, 4) for k, v in out[run].items()}, flush=True)
Path("fve_diag2.json").write_text(json.dumps(out, indent=1))
