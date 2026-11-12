"""Aggregate calibration shards: per (type, target gap) cell. EXPLORATORY (planted labels, fit/select only)."""
import glob, json, re, sys
from collections import defaultdict
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "calib_out"
cells = defaultdict(list)
for f in sorted(glob.glob(f"{D}/calib_B_*_s*.json")):
    m = re.search(r"calib_B_(\w+?)_([0-9.]+)_s(\d+)\.json", f); ty, gap = m.group(1), float(m.group(2))
    d = json.load(open(f)); cells[(ty, gap)].append(d)
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(c - h, 2), round(c + h, 2)
print(f"{'type':7s} {'target':>6s} {'nom':>6s} {'att':>3s} {'n':>3s} | {'mean G':>7s} {'sd':>6s} {'orac_sel':>8s} {'G/orac':>6s} | {'pass.05':>8s} {'[Wilson]':>12s} {'pass.025':>8s} | {'S':>7s} {'Gmax4':>7s} {'conv%':>5s}")
rows = []
for (ty, gap), ds in sorted(cells.items()):
    reps = [r for d in ds for r in d["reps"]]; dirs = [x for d in ds for x in d["dirs"]]
    G = np.array([r["G"] for r in reps]); orc = np.array([r["oracle_select_gap"] for r in reps]); n = len(reps)
    k05 = sum(r["pass05"] for r in reps); k025 = sum(r["pass025"] for r in reps)
    nom = np.mean([x["nominal_gap"] for x in dirs]); att = all(x["attainable"] for x in dirs)
    conv = np.mean([all(r["converged"]) for r in reps]) * 100
    ratio = G.mean() / orc.mean() if abs(orc.mean()) > 1e-6 else float("nan")
    print(f"{ty:7s} {gap:6.3f} {nom:6.3f} {'Y' if att else 'N':>3s} {n:3d} | {G.mean():7.4f} {G.std():6.4f} {orc.mean():8.4f} {ratio:6.2f} | {k05/n:8.2f} {str(wilson(k05,n)):>12s} {k025/n:8.2f} | {np.mean([r['S'] for r in reps]):7.4f} {np.mean([r['G_max4'] for r in reps]):7.4f} {conv:5.0f}")
    rows.append({"type": ty, "target": gap, "nominal": nom, "attainable": att, "n": n, "mean_G": G.mean(), "sd_G": G.std(), "oracle_select_gap": orc.mean(), "pass05": k05 / n, "pass025": k025 / n, "mean_S": float(np.mean([r['S'] for r in reps]))})
print("\nleak R^2 (CV ridge on FIT; how much of each planted component ONE position predicts) from the first direction of each cell:")
for (ty, gap), ds in sorted(cells.items()):
    for d in ds:
        for x in d["dirs"]:
            if "leak_r2" in x: print(ty, gap, json.dumps(x["leak_r2"])); break
        break
json.dump(rows, open(f"{D}/calib_summary.json", "w"), indent=1)
