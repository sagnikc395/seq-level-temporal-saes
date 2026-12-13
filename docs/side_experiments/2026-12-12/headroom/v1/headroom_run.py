"""COOK driver for headroom.py (HEADROOM_SPEC.md).  One GPU.  Read-only on the dictionary and the cache; writes one JSON.
python headroom_run.py RESULTS_DIR ACTS_DIR RUN_NAME OUT.json [--n-fit 60 --n-select 12 --n-test 30]"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import headroom as H
from stsae.data.activations import CacheMeta, XConvention
from stsae.eval.core import load_run
from stsae.positions import g_region

ap = argparse.ArgumentParser()
ap.add_argument("results"); ap.add_argument("acts"); ap.add_argument("run"); ap.add_argument("out")
ap.add_argument("--n-fit", type=int, default=60); ap.add_argument("--n-select", type=int, default=12); ap.add_argument("--n-test", type=int, default=30)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
assert dev == "cuda" or os.environ.get("HEADROOM_ALLOW_CPU"), "no GPU: refusing to run on CPU"
GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
T0 = time.time(); stamp = {}
def tick(k): stamp[k] = round(time.time() - T0, 1); print(f"[{stamp[k]:8.1f}s] {k}", flush=True)

torch.set_grad_enabled(False)
model, cfg = load_run(Path(a.results) / a.run, device=dev)
stored = json.load(open(Path(a.results) / a.run / "metrics.json"))
meta = CacheMeta.load(a.acts); xc = XConvention(meta.scale, True, meta.d_model, context=a.acts)
d = meta.d_model; k_max = int(getattr(model.cfg, "k_max", 8))
pin = cfg["data"].get("pin") or {}
# the dictionary must have been trained on this cache: same root, same layer, and the pinned model name when the config has one
assert Path(cfg["data"]["root"]).resolve() == Path(a.acts).resolve() and cfg["data"]["layer"] == meta.layer \
    and (pin.get("model_name") in (None, meta.model_name)), (
    f"dictionary was trained on {cfg['data']['root']} (layer {cfg['data']['layer']}, model {pin.get('model_name')}); cache is {a.acts} ({meta.model_name}, layer {meta.layer}); forgot TAG=dd?")
shards = sorted(Path(a.acts).glob("shard_*.safetensors")); idx = lambda p: int(p.stem.split("_")[1])
test = [p for p in shards if idx(p) % 10 == 9][: a.n_test]; sel = [p for p in shards if idx(p) % 10 == 8][: a.n_select]
fit = [p for p in shards if idx(p) % 10 not in (8, 9)][: a.n_fit]
assert not ({*test} & {*sel} | {*test} & {*fit} | {*sel} & {*fit}), "splits overlap"
gen = torch.Generator(device=dev).manual_seed(a.seed)
pos = None

def batches(path):
    global pos
    acts = load_file(str(path))["acts"]
    if acts.shape[0] != 4096:                                    # skip a partial last shard
        return
    # consecutive windows of a packed shard can be one document: permute the windows so the other-window control never draws a neighbour of the same document
    acts = acts[torch.randperm(acts.shape[0], generator=torch.Generator().manual_seed(a.seed * 100003 + int(path.stem.split("_")[1])))]
    for i in range(0, acts.shape[0], a.bs):
        x = xc(acts[i:i + a.bs].to(dev).float())
        if pos is None:
            g = g_region(x.shape[1], k_max); pos = torch.arange(g.start, x.shape[1] - 3, device=dev)   # G' = G minus its last 3 positions
        r = x - model.decode(model.encode(x, use_threshold=True))
        yield x, r

# ---- pass 1: Grams on the fit shards
acc7 = H.Acc(7 * d, d, dev); acc_s = H.Acc(4 * d, d, dev); acc_o = H.Acc(4 * d, d, dev)
for p in fit:
    for x, r in batches(p):
        R = H.target(r, pos); acc7.add(H.blocks(x, pos), R); acc_s.add(H.shuffle_past(x, pos, gen), R); acc_o.add(H.other_window(x, pos, gen), R)
    print(f"  fit shard {idx(p)} rows so far {acc7.n}", flush=True)
tick("pass1_fit_done")
fits = {lam: {**{k: acc7.ridge(lam, H.sel_idx(o, d)) for k, o in H.VARIANTS.items()},
              "shuffle_past": acc_s.ridge(lam), "other_window": acc_o.ridge(lam)} for lam in GRID}
fits = {lam: {k: (W.to(dev), b.to(dev)) for k, (W, b) in f.items()} for lam, f in fits.items()}      # move the weights to the GPU once
tick("ridge_solved")

# ---- pass 1b: choose the penalty per variant and per control on the select shards (direct prediction error)
names = (*H.VARIANTS, *H.CONTROLS); sel_sse = {lam: {k: 0.0 for k in names} for lam in GRID}
for p in sel:
    for x, r in batches(p):
        R = H.target(r, pos); X7 = H.blocks(x, pos)
        feats = {k: X7[:, H.sel_idx(o, d)] for k, o in H.VARIANTS.items()}
        feats["shuffle_past"] = H.shuffle_past(x, pos, gen); feats["other_window"] = H.other_window(x, pos, gen)
        for lam in GRID:
            for k in names:
                W, b = fits[lam][k]; sel_sse[lam][k] += H.sse(feats[k], R, W, b)
best = {k: min(GRID, key=lambda lam: sel_sse[lam][k]) for k in names}
chosen = {k: fits[best[k]][k] for k in names}
tick("pass1b_select_done")

# ---- pass 2: score the test shards directly with the chosen fits, one sums-dict per shard
def merge(s, t):
    for k, v in t.items():
        s[k] = (s[k] + v) if k in s else v
    return s
shard_sums = []
for p in test:
    s = {}
    for x, r in batches(p):
        merge(s, {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in H.shard_sums(x, r, pos, chosen, gen).items()})
    shard_sums.append(s); print(f"  test shard {idx(p)} rows {s['n']}", flush=True)
tick("pass2_test_done")

summ = H.summarize(shard_sums); ci = H.bootstrap_Q(shard_sums, seed=a.seed)
gates = {"sae_fve_vs_stored_abs_diff": abs(summ["fve_sae"] - stored["fve"]), "gate_fve_within_0.005": abs(summ["fve_sae"] - stored["fve"]) <= 0.005,
         "other_window_dFVE": summ["dFVE"]["other_window"], "gate_null_within_0.002": abs(summ["dFVE"]["other_window"]) <= 0.002}
out = {"run": a.run, "arm": cfg.get("arm"), "k": stored.get("k"), "scale_c": meta.scale, "positions": [int(pos[0]), int(pos[-1])],
       "shards": {"fit": [idx(p) for p in fit], "select": [idx(p) for p in sel], "test": [idx(p) for p in test]}, "grid": GRID, "chosen_lambda_rel": best,
       "select_sse": {str(l): v for l, v in sel_sse.items()}, "summary": summ, "Q_ci95": ci, "Q_halfwidth": (ci[1] - ci[0]) / 2,
       "residual_share_Q": summ["Q"] / (1 - summ["fve_sae"]), "stored_fve": stored["fve"], "gates": gates, "seconds": stamp, "seed": a.seed,
       "headroom_py_sha256": hashlib.sha256(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "headroom.py"), "rb").read()).hexdigest(),
       "per_shard_sums": [{k: (v.tolist() if torch.is_tensor(v) else v) for k, v in s.items()} for s in shard_sums]}
Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("run", "summary", "Q_ci95", "Q_halfwidth", "gates", "chosen_lambda_rel", "seconds")}, indent=1))
