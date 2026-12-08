"""Calibration figure for the workshop paper: what a planted gain looks like to the probe readers.

Reads the calibration shards (diag/calib_B_<type>_<gap>_s<k>.json, structural, hook 9, deduped).  One point per planted direction (mean over its
label draws, since draws within a direction are dependent), grouped by planting type and nominal gap.  Left panel: achieved oracle gap on the select
split against the fitted window-minus-single gap G.  Right panel: the shared-minus-separate AUROC, which is -S (the stored S has the opposite sign
to the primary contrast).  Prints a table of cell counts and means.  Nothing here is a paper result until the figure is regenerated from committed
artifacts.  Usage: python workshop_calibration.py --diag ~/stsae_stage1/diag --out DIR
"""
import argparse, collections, glob, json, statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--diag", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
cells = collections.defaultdict(lambda: collections.defaultdict(list))        # (type, gap) -> (shard, dir) -> reps
for f in sorted(glob.glob(str(Path(a.diag) / "calib_B_*.json"))):
    d = json.load(open(f)); ar = d["args"]
    if ar.get("behavior", "structural") != "structural" or ar.get("hook", 9) != 9:
        continue
    for r in d["reps"]:
        cells[(ar["type"], ar["target_gap"])][(ar.get("shard", 0), r.get("dir"))].append(r)
rows = []
for (typ, gap), dirs in sorted(cells.items()):
    pts = [(st.mean(r["G"] for r in rs), st.mean(-r["S"] for r in rs), st.mean(r["oracle_select_gap"] for r in rs if r.get("oracle_select_gap") is not None) if any(r.get("oracle_select_gap") is not None for r in rs) else float("nan"))
           for rs in dirs.values()]
    rows.append({"type": typ, "nominal_gap": gap, "n_dirs": len(pts), "n_reps": sum(len(v) for v in dirs.values()), "G_mean": st.mean(p[0] for p in pts),
                 "G_sd_dirs": st.pstdev(p[0] for p in pts), "shared_minus_separate_mean": st.mean(p[1] for p in pts), "oracle_mean": st.mean(p[2] for p in pts), "pts": pts})
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
with open(out / "calibration_cells.csv", "w") as fh:
    fh.write("type,nominal_gap,n_dirs,n_reps,oracle_select_gap_mean,G_mean,G_sd_across_dirs,shared_minus_separate_mean\n")
    for r in rows:
        fh.write(f"{r['type']},{r['nominal_gap']},{r['n_dirs']},{r['n_reps']},{r['oracle_mean']:.4f},{r['G_mean']:.4f},{r['G_sd_dirs']:.4f},{r['shared_minus_separate_mean']:.4f}\n")
        print(f"{r['type']:7s} nominal {r['nominal_gap']:<6} dirs {r['n_dirs']:3d} reps {r['n_reps']:3d} oracle {r['oracle_mean']:.4f} G {r['G_mean']:+.4f} (sd {r['G_sd_dirs']:.4f}) shared-separate {r['shared_minus_separate_mean']:+.4f}")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
colors = {"avg": "C0", "twodir": "C1", "avgdir": "C2", "xor": "C3"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
for r in rows:
    if r["type"] == "xor":
        continue
    c = colors.get(r["type"], "grey")
    ax[0].scatter([p[2] for p in r["pts"]], [p[0] for p in r["pts"]], s=14, alpha=0.45, color=c)
    ax[0].errorbar(r["oracle_mean"], r["G_mean"], yerr=r["G_sd_dirs"], fmt="o", color=c, capsize=3, mfc="white")
    ax[1].scatter([r["nominal_gap"]] * len(r["pts"]), [p[1] for p in r["pts"]], s=14, alpha=0.45, color=c)
ax[0].axhline(0, color="grey", lw=0.8); ax[0].plot([0, 0.055], [0, 0.055], ls=":", color="black", lw=0.8)
ax[0].set(xlabel="achieved oracle gap (select split)", ylabel="fitted window-minus-single gap G", title="Recovery of a planted gap")
ax[1].axhline(0, color="grey", lw=0.8)
ax[1].set(xlabel="nominal planted gap", ylabel="shared minus separate AUROC (= -S)", title="Shared vs separate readers")
for typ in ("avg", "twodir", "avgdir"):
    ax[0].scatter([], [], color=colors[typ], label=typ)
ax[0].legend(title="planting")
fig.savefig(out / "workshop_calibration.png", dpi=160)
print(out / "workshop_calibration.png")
