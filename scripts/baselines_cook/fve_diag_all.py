"""Re-score finished baseline SAEs under several FVE conventions on the same windows (diagnostic only; reads results, writes JSON)."""
import json, sys, torch
from pathlib import Path
from stsae.eval.core import load_run
from stsae.data.activations import CachedShardLoader

results, acts, layer_tag, n_batches = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
runs = sys.argv[5:]
dev = "cuda"
out = {}
for run in runs:
    model, cfg = load_run(results / run, device=dev)
    loader = iter(CachedShardLoader(acts, batch_size=16, device=dev, dtype=torch.float32, seed=1234))
    d = model.b_dec.shape[0]
    # accumulators: per (mode, region): n, sum x, sum x^2, sum r, sum r^2 (per dim), plus l0
    acc = {}
    def a(mode, reg):
        return acc.setdefault((mode, reg), dict(n=0, sx=torch.zeros(d, dtype=torch.float64, device=dev), sxx=torch.zeros(d, dtype=torch.float64, device=dev),
                                                sr=torch.zeros(d, dtype=torch.float64, device=dev), srr=torch.zeros(d, dtype=torch.float64, device=dev), l0=0.0))
    with torch.no_grad():
        for _ in range(n_batches):
            x = next(loader).float()                                   # [B, L, d]
            for mode, thr in (("threshold", True), ("batch_topk", False)):
                acts_ = model.encode(x, use_threshold=thr)
                xh = model.decode(acts_)
                r = x - xh
                l0 = (acts_ != 0).float().sum(1)                       # [B, L]
                for reg, sl in (("G", slice(14, None)), ("all", slice(0, None)), ("first14", slice(0, 14))):
                    A = a(mode, reg); xs, rs = x[:, sl].reshape(-1, d).double(), r[:, sl].reshape(-1, d).double()
                    A["n"] += xs.shape[0]; A["sx"] += xs.sum(0); A["sxx"] += (xs ** 2).sum(0)
                    A["sr"] += rs.sum(0); A["srr"] += (rs ** 2).sum(0); A["l0"] += float(l0[:, sl].sum())
    res = {}
    for (mode, reg), A in acc.items():
        n = A["n"]; varx = A["sxx"] - A["sx"] ** 2 / n; sse = A["srr"]; varr = A["srr"] - A["sr"] ** 2 / n
        top = torch.topk(varx, 5).indices
        res[f"{mode}/{reg}"] = dict(
            fve_ours=float(1 - sse.sum() / varx.sum()),
            fve_paper_style=float(1 - varr.sum() / varx.sum()),
            l0=A["l0"] / n,
            top5_dims_share_of_variance=float(varx[top].sum() / varx.sum()),
            top5_dims_fve=[float(1 - sse[i] / varx[i]) for i in top],
            non_top5_fve=float(1 - (sse.sum() - sse[top].sum()) / (varx.sum() - varx[top].sum())),
            mean_sq_norm=float(A["sxx"].sum() / n))
    out[run] = res
    print(run, {k: round(v["fve_ours"], 4) for k, v in res.items()}, flush=True)
Path(sys.argv[0]).with_name("fve_diag_all.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
