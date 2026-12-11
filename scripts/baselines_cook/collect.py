"""Collect the baseline runs into one table: results/<run>/metrics.json -> baselines.csv + baselines.md.
Usage: python collect.py RESULTS_DIR OUT_PREFIX"""
import csv, json, sys, statistics as st
from pathlib import Path

res, out = Path(sys.argv[1]), Path(sys.argv[2])
KEYS = ["fve", "loss_recovered", "kl", "frac_alive", "trace_l0", "effective_l0", "measured_writes_mean", "tokens", "step", "n_atoms", "k", "motif_frac_onset"]
rows = []
for d in sorted(res.glob("bt16k-*")):
    f = d / "metrics.json"
    if not f.exists():
        continue
    m = json.load(open(f))
    parts = d.name.removeprefix("bt16k-").split("-")  # batchtopk-s0-b50M[-tag]
    arm, seed, bud = parts[:3]; tag = "-".join(parts[3:])
    if "loss_recovered" not in m:      # evaluation not merged yet: the fve here would be one training batch
        continue
    w = m.get("measured_writes_mean")
    if w is None or not 18 <= w <= 22:   # the fairness constraint: write count 20 +/- 10%; off-budget rows are not tabulated
        print(f"[OFF-BUDGET, excluded] {d.name}: measured_writes_mean={w}"); continue
    rows.append({"run_id": d.name, "arm": arm, "tag": tag, "seed": int(seed[1:]), "budget": bud[1:], **{k: m.get(k) for k in KEYS}})
cols = ["run_id", "arm", "tag", "seed", "budget"] + KEYS
with open(f"{out}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)

def fmt(v, p=4):
    return "-" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))

PAPER = {"batchtopk": 0.94, "tsae": 0.93}   # token-order/arm rows without a paper number show "-"
lines = ["| arm | budget | seeds | FVE mean (min-max) | CE-loss recovered | frac_alive | trace L0 | paper FVE |", "|---|---|---|---|---|---|---|---|"]
for arm in sorted({r["arm"] for r in rows}, key=lambda a: (a not in PAPER, a)):
    for bud in ("50M", "150M", "500M"):
        g = [r for r in rows if r["arm"] == arm and r["budget"] == bud and r["fve"] is not None and not r["tag"]]
        if not g:
            continue
        f = [r["fve"] for r in g]
        lr = [r["loss_recovered"] for r in g if r["loss_recovered"] is not None]
        fa = [r["frac_alive"] for r in g if r["frac_alive"] is not None]
        l0 = [r["trace_l0"] for r in g if r["trace_l0"] is not None]
        lines.append(f"| {arm} | {bud} | {len(g)} | {st.mean(f):.4f} ({min(f):.4f}-{max(f):.4f}) | "
                     f"{fmt(st.mean(lr)) if lr else '-'} | {fmt(st.mean(fa)) if fa else '-'} | {fmt(st.mean(l0), 2) if l0 else '-'} | {'~' + str(PAPER[arm]) if arm in PAPER else '-'} |")
Path(f"{out}.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines)); print(f"{len(rows)} runs")

variants = [r for r in rows if r["tag"]]
if variants:
    print("\nvariants:"); [print(f'  {r["run_id"]}: FVE {r["fve"]:.4f}  CE-rec {fmt(r["loss_recovered"])}  alive {fmt(r["frac_alive"])}') for r in variants]
