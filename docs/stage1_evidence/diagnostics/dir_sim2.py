"""Noise-corrected per-position class-direction similarity, FIT split only (never select/test). Exploratory.
v1 compared d_tau with d_0 on the SAME records, which inflates cosines (shared record noise). v2 uses random splits:
  self[tau]  = mean cos( d_tau(half1), d_tau(half2) )          (reproducibility of the direction at offset tau)
  cross[tau] = mean cos( d_tau(half1), d_0(half2) ) and the symmetric one
  corrected[tau] = cross[tau] / sqrt(self[tau] * self[0])      (disattenuated cosine; undefined if self <= 0.05)
Usage: python dir_sim2.py --pipe A|B
"""
import argparse, json
from pathlib import Path
import numpy as np
from stsae.measure import run_behavior as rb

ap = argparse.ArgumentParser(); ap.add_argument("--pipe", required=True); a = ap.parse_args()
root = Path(rb.__file__).resolve().parents[3]
acts_root, fid = ("runs/acts_dd", "v1_20261109_dd") if a.pipe == "B" else ("runs/acts", "v1_20261109")
rng = np.random.default_rng(0); NS = 40; out = {}
def cos(u, v): return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
for beh in ("structural", "entities", "langswitch", "persistence"):
    res = rb.load_behavior_dataset(behavior=beh, input_file=root/"data"/"behaviors"/rb.DEFAULT_BEHAVIOR_FILENAMES[beh], check_documented_counts=False)
    t, y, split, cluster, pair, rkey, excl, meta = res
    t = np.asarray(t); y = np.asarray(y); cl = np.asarray(cluster)
    fit = np.where(np.asarray(split) == "fit")[0]; fit = fit[(t[fit] - 7) >= 0]   # same records at every tau
    uc = np.unique(cl[fit])
    for hook in (0, 4, 9, 11):
        H = np.load(root/acts_root/f"s1-{beh}-{fid}"/beh/f"hs{hook}.npy", mmap_mode="r")
        if len(res.kept_indices) < H.shape[0]: H = H[res.kept_indices]
        X = {tau: np.stack([H[i, t[i] - tau] for i in fit]).astype(np.float64) for tau in range(8)}
        yy = y[fit]; cc = cl[fit]
        self_c = np.zeros(8); cross_c = np.zeros(8)
        for _ in range(NS):                       # split by cluster (pair/quad/doc) so halves are independent
            perm = rng.permutation(uc); s1 = np.isin(cc, perm[: len(perm)//2]); s2 = ~s1
            if min(yy[s1].min(), yy[s2].min()) == 1 or max(yy[s1].max(), yy[s2].max()) == 0: continue
            def d(tau, m): return X[tau][m & (yy == 1)].mean(0) - X[tau][m & (yy == 0)].mean(0)
            d0_1, d0_2 = d(0, s1), d(0, s2)
            for tau in range(8):
                dt1, dt2 = d(tau, s1), d(tau, s2)
                self_c[tau] += cos(dt1, dt2) / NS
                cross_c[tau] += 0.5 * (cos(dt1, d0_2) + cos(dt2, d0_1)) / NS
        corr = [round(float(cross_c[k] / np.sqrt(self_c[k] * self_c[0])), 3) if self_c[k] > 0.05 and self_c[0] > 0.05 else None for k in range(8)]
        out[f"{beh}/hook{hook}"] = {"self": [round(float(v), 3) for v in self_c], "cross_to_tau0": [round(float(v), 3) for v in cross_c], "corrected": corr, "n_fit_records": int(len(fit))}
        print(beh, hook, out[f"{beh}/hook{hook}"], flush=True)
json.dump(out, open(f"dir_sim2_{a.pipe}.json", "w"), indent=1)
