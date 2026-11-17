"""Per-position class-direction similarity on the FIT split only (never select/test). Exploratory.
For each behavior and hook: d_tau = mean(h[t-tau] | y=1) - mean(h[t-tau] | y=0) over FIT records, tau = 0..7.
Report ||d_tau|| and cos(d_tau, d_0). Noise reference: cos between d_0 from two random halves of the fit records.
Usage: python dir_sim.py --pipe A|B
"""
import argparse, json, os
from pathlib import Path
import numpy as np
from stsae.measure import run_behavior as rb

ap = argparse.ArgumentParser(); ap.add_argument("--pipe", required=True); a = ap.parse_args()
root = Path(rb.__file__).resolve().parents[3]
acts_root, fid = ("runs/acts_dd", "v1_20261109_dd") if a.pipe == "B" else ("runs/acts", "v1_20261109")
rng = np.random.default_rng(0); out = {}
for beh in ("structural", "entities", "langswitch", "persistence"):
    res = rb.load_behavior_dataset(behavior=beh, input_file=root/"data"/"behaviors"/rb.DEFAULT_BEHAVIOR_FILENAMES[beh], check_documented_counts=False)
    t, y, split, cluster, pair, rkey, excl, meta = res
    fit = np.where(np.asarray(split) == "fit")[0]
    t = np.asarray(t); y = np.asarray(y)
    for hook in (0, 4, 9, 11):
        H = np.load(root/acts_root/f"s1-{beh}-{fid}"/beh/f"hs{hook}.npy", mmap_mode="r")
        if len(res.kept_indices) < H.shape[0]: H = H[res.kept_indices]
        d = {}
        for tau in range(8):
            ok = fit[(t[fit] - tau) >= 0]
            X = np.stack([H[i, t[i] - tau] for i in ok]).astype(np.float64); yy = y[ok]
            d[tau] = X[yy == 1].mean(0) - X[yy == 0].mean(0)
        cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
        # noise reference: split-half cosine of d_0
        perm = rng.permutation(len(fit)); h1, h2 = fit[perm[:len(fit)//2]], fit[perm[len(fit)//2:]]
        def d0(idx):
            X = np.stack([H[i, t[i]] for i in idx]).astype(np.float64); yy = y[idx]; return X[yy == 1].mean(0) - X[yy == 0].mean(0)
        out[f"{beh}/hook{hook}"] = {"norm": [round(float(np.linalg.norm(d[k])), 3) for k in range(8)],
            "cos_to_tau0": [round(cos(d[k], d[0]), 3) for k in range(8)], "split_half_cos_tau0": round(cos(d0(h1), d0(h2)), 3), "n_fit": int(len(fit))}
        print(beh, hook, out[f"{beh}/hook{hook}"], flush=True)
json.dump(out, open(f"dir_sim_{a.pipe}.json", "w"), indent=1)
