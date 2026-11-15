"""Positive-control calibration v2 of the Stage 1 H1 pipeline on REAL activations. EXPLORATORY: fit/select splits only,
planted labels. Informs the design of an H1-v2 only; never re-renders any pipeline A/B verdict. (reviewed 2026-11-11)
Planted types (labels depend on projections of real hs[hook] activations; directions drawn in STANDARDIZED space):
  twodir : z0 + rho*z2, two different random directions at offsets 0 and 2
  avg    : z0 + rho*(z1+z2+z3), ONE random direction at offsets 0..3
  avgdir : same as avg but the direction is structural's class-mean-difference direction at offset 0 (FIT split only)
  xor    : sign(z0)*sign(z2)  (nonlinear; a linear window cannot read it; its 'nominal gap' is a NONLINEAR oracle gap)
Baseline matches the real pipeline: tau* chosen on FIT (best CV AUROC among singles at offsets 0..3), that ONE single probe
is scored on SELECT. The max-of-4-on-select baseline is logged as a conservative secondary column. control_K_4 never binds
(recompute audit) and is not fitted. Pass = G>=0.03 and bootstrap p < 0.05; also logged at p < 0.025 (Holm over two behaviors).
Per replicate we log nominal gap, oracle-on-select gap, realized G (so possible causes of the under-reading
can be told apart) and, once per run, cross-validated ridge R^2 of each planted component from each single position.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict, KFold
from stsae.measure import probes, features as F, run_behavior as rb

ap = argparse.ArgumentParser()
ap.add_argument("--pipe", default="B"); ap.add_argument("--type", required=True, choices=["twodir", "avg", "avgdir", "xor"])
ap.add_argument("--target-gap", type=float, default=0.0); ap.add_argument("--reps", type=int, default=16)
ap.add_argument("--labels-per-dir", type=int, default=4); ap.add_argument("--n-fit", type=int, default=0); ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--target-single-auc", type=float, default=0.76); ap.add_argument("--hook", type=int, default=9)
ap.add_argument("--behavior", default="structural"); ap.add_argument("--B", type=int, default=500); ap.add_argument("--out", required=True)
a = ap.parse_args()
assert os.environ.get("OMP_NUM_THREADS") == "1"
root = Path(rb.__file__).resolve().parents[3]
acts_root, fid = ("runs/acts_dd", "v1_20261109_dd") if a.pipe == "B" else ("runs/acts", "v1_20261109")
beh = a.behavior
res = rb.load_behavior_dataset(behavior=beh, input_file=root/"data"/"behaviors"/rb.DEFAULT_BEHAVIOR_FILENAMES[beh], check_documented_counts=False)
t, y_real, split, cluster, pair, rkey, excl, meta = res
H = np.load(root/acts_root/f"s1-{beh}-{fid}"/beh/f"hs{a.hook}.npy", mmap_mode="r")
if len(res.kept_indices) < H.shape[0]: H = H[res.kept_indices]
split = np.asarray(split, dtype=object); keep = np.where(split != "test")[0]            # test records never loaded
H = np.ascontiguousarray(H[keep]); t = np.asarray(t)[keep]; split = split[keep]; cluster = np.asarray(cluster, dtype=object)[keep]
pair = np.asarray(pair, dtype=object)[keep]; rk = np.asarray(rkey, dtype=object)[keep]; y_real = np.asarray(y_real)[keep]
if a.n_fit > 0:                                                                          # learning curve: use only about n_fit fit records (whole clusters)
    rs = np.random.default_rng(555 + a.shard); fit0 = np.where(split == "fit")[0]; ucf = np.unique(cluster[fit0]); rs.shuffle(ucf); chosen, cnt = [], 0
    for c in ucf:
        m = fit0[cluster[fit0] == c]; chosen.append(m); cnt += len(m)
        if cnt >= a.n_fit: break
    use = np.concatenate(chosen + [np.where(split == "select")[0]])
    H, t, split, cluster, pair, rk, y_real = H[use], t[use], split[use], cluster[use], pair[use], rk[use], y_real[use]
assert "test" not in set(split); N = len(split); rows = np.arange(N)
fit_i = np.where(split == "fit")[0]; sel = np.where(split == "select")[0]
print(f"records {N} (fit {len(fit_i)}, select {len(sel)} records in {len(np.unique(cluster[sel]))} select clusters)", flush=True)

Hs = {}
for tau in range(4):                                                                    # standardize per column with FIT statistics, as the probes do
    X = H[rows, t - tau].astype(np.float64); mu = X[fit_i].mean(0); sd = X[fit_i].std(0) + 1e-8
    Hs[tau] = (X - mu) / sd
sig = lambda x: 1 / (1 + np.exp(-x))
def unit(rng): v = rng.standard_normal(H.shape[2]); return v / np.linalg.norm(v)
def zproj(tau, v): z = Hs[tau] @ v; return (z - z.mean()) / z.std()
def exp_auc(s, p):
    o = np.argsort(s); p = p[o]; q = 1 - p; cum0 = np.cumsum(q) - q
    return float((p * cum0).sum() / (p.sum() * q.sum() - (p * q).sum()))
def auroc(y, s):
    r = rankdata(s); n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def build(dir_seed):
    rng = np.random.default_rng(dir_seed)
    if a.type in ("twodir", "xor"): Z = {0: zproj(0, unit(rng)), 2: zproj(2, unit(rng))}
    elif a.type == "avg": v = unit(rng); Z = {k: zproj(k, v) for k in range(4)}
    else:
        d = Hs[0][fit_i][y_real[fit_i] == 1].mean(0) - Hs[0][fit_i][y_real[fit_i] == 0].mean(0); v = d / np.linalg.norm(d); Z = {k: zproj(k, v) for k in range(4)}
    return Z
def score_of(Z, rho):
    if a.type == "twodir": return Z[0] + rho * Z[2]
    if a.type in ("avg", "avgdir"): return Z[0] + rho * (Z[1] + Z[2] + Z[3])
    return np.sign(Z[0]) * np.sign(Z[2])
def kappa_for(Z, target):
    lo, hi = 0.0, 10.0
    for _ in range(40):
        mid = (lo + hi) / 2; (lo, hi) = (mid, hi) if exp_auc(Z[0], sig(mid * Z[0])) < target else (lo, mid)
    return (lo + hi) / 2
def probs(Z, rho, kap): s = score_of(Z, rho); return sig(kap * (s if a.type == "xor" else s / Z[0].std()))
def nominal(Z, rho, kap):
    p = probs(Z, rho, kap); sc = score_of(Z, rho); return exp_auc(sc, p) - max(exp_auc(z, p) for z in Z.values()), exp_auc(sc, p)
def setup(Z):
    kap = 1.5 if a.type == "xor" else kappa_for(Z, a.target_single_auc)
    if a.type == "xor": return kap, 0.0, True, nominal(Z, 0.0, kap)[0]
    grid = np.linspace(0, 1.5, 61); gaps = np.array([nominal(Z, r, kap)[0] for r in grid])
    if a.target_gap == 0: return kap, 0.0, True, float(gaps[0])
    ok = np.where(gaps >= a.target_gap)[0]
    if len(ok): rho = float(grid[ok[0]]); return kap, rho, True, float(gaps[ok[0]])
    return kap, float(grid[int(gaps.argmax())]), False, float(gaps.max())              # target not attainable: flagged, never quote vs the target

def leak_r2(Z):                                                                       # how much of each planted component a SINGLE position can predict (FIT only, 3-fold CV ridge)
    out = {}
    for k, z in Z.items():
        out[f"z{k}"] = {}
        for j in range(4):
            if j == k and a.type != "avg": pass
            best = -9
            for alpha in (1e2, 1e3, 1e4):
                pred = cross_val_predict(Ridge(alpha=alpha), Hs[j][fit_i], z[fit_i], cv=KFold(3, shuffle=True, random_state=0))
                r2 = 1 - ((z[fit_i] - pred) ** 2).sum() / ((z[fit_i] - z[fit_i].mean()) ** 2).sum(); best = max(best, float(r2))
            out[f"z{k}"][f"from_h{j}"] = round(best, 3)
    return out

reps = []; meta_out = {"args": vars(a), "dirs": []}; ucs = np.unique(cluster[sel]); idx_by = {c: np.where(cluster[sel] == c)[0] for c in ucs}
n_dirs = max(1, int(np.ceil(a.reps / a.labels_per_dir))) if a.type != "avgdir" else 1
for dj in range(n_dirs):
    Z = build(1234 + 1000 * a.shard + dj); kap, rho, attainable, ng = setup(Z); p_i = probs(Z, rho, kap)
    info = {"dir": dj, "kappa": kap, "rho": rho, "attainable": attainable, "nominal_gap": ng, "oracle_auc": exp_auc(score_of(Z, rho), p_i),
            "nominal_single_aucs": {k: exp_auc(z, p_i) for k, z in Z.items()}}
    if dj == 0: info["leak_r2"] = leak_r2(Z)
    meta_out["dirs"].append(info); print("DIR", json.dumps(info), flush=True)
    for l in range(a.labels_per_dir if a.type != "avgdir" else a.reps):
        r = len(reps)
        if r >= a.reps: break
        t0 = time.time(); rng = np.random.default_rng(777 + 100000 * a.shard + r)
        y = (rng.random(N) < p_i).astype(int)
        b = F.RecordBatch(H=H, t=t, y=y, split=split, cluster=cluster, pair=pair, record_key=rk)
        singles = {tau: probes.train_single(b, tau, seed=42) for tau in range(4)}
        wu = probes.train_window(b, K=4, tied=False, seed=42); wt = probes.train_window(b, K=4, tied=True, seed=42)
        tau_star = int(max(range(4), key=lambda k: singles[k].best_cv_auroc))           # chosen on FIT CV
        ys = y[sel]
        sc = {f"s{k}": singles[k].predict_proba(F.extract_single(b, k, indices=sel)) for k in range(4)}
        sc["wu"] = wu.predict_proba(F.extract_window_untied(b, 4, indices=sel)); sc["wt"] = wt.predict_proba(F.extract_window_tied(b, 4, indices=sel))
        au = {k: auroc(ys, v) for k, v in sc.items()}
        G = au["wu"] - au[f"s{tau_star}"]; G4 = au["wu"] - max(au[f"s{k}"] for k in range(4)); S = au["wu"] - au["wt"]
        Gb = []
        for _ in range(a.B):
            dr = rng.choice(ucs, size=len(ucs), replace=True); ii = np.concatenate([idx_by[c] for c in dr]); yb = ys[ii]
            if yb.sum() in (0, len(yb)): continue
            Gb.append(auroc(yb, sc["wu"][ii]) - auroc(yb, sc[f"s{tau_star}"][ii]))
        Gb = np.array(Gb); pv = float((1 + (Gb <= 0).sum()) / (len(Gb) + 1))
        osel = auroc(ys, score_of(Z, rho)[sel]); comp = {k: auroc(ys, z[sel]) for k, z in Z.items()}
        rec = {"rep": r, "dir": dj, "G": float(G), "G_max4": float(G4), "S": float(S), "p": pv, "pass05": bool(G >= 0.03 and pv < 0.05), "pass025": bool(G >= 0.03 and pv < 0.025),
               "ci": [float(np.percentile(Gb, 2.5)), float(np.percentile(Gb, 97.5))], "tau_star": tau_star, "oracle_select_gap": float(osel - max(comp.values())),
               "auroc": {k: float(v) for k, v in au.items()}, "converged": [bool(singles[k].converged) for k in range(4)] + [bool(wu.converged), bool(wt.converged)],
               "c_edge": [bool(singles[k].c_at_edge) for k in range(4)] + [bool(wu.c_at_edge), bool(wt.c_at_edge)], "sec": round(time.time() - t0)}
        reps.append(rec); print(json.dumps({k: rec[k] for k in ("rep", "dir", "G", "G_max4", "S", "p", "pass05", "oracle_select_gap", "sec")}), flush=True)
        json.dump({**meta_out, "reps": reps}, open(a.out, "w"), indent=1)
Gs = np.array([x["G"] for x in reps]); ngm = np.mean([d["nominal_gap"] for d in meta_out["dirs"]])
print(f"SUMMARY {a.type} target {a.target_gap} nominal(mean over dirs) {ngm:.4f} attainable {all(d['attainable'] for d in meta_out['dirs'])}: mean G {Gs.mean():.4f} sd {Gs.std():.4f} "
      f"mean oracle_select_gap {np.mean([x['oracle_select_gap'] for x in reps]):.4f} pass05 {np.mean([x['pass05'] for x in reps]):.2f} pass025 {np.mean([x['pass025'] for x in reps]):.2f} mean S {np.mean([x['S'] for x in reps]):.4f}")
