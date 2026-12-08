"""Every number in paper/stage1.tex comes from here: reads the saved artifacts and writes paper/stage1_numbers.tex, one \\val{key} macro per number.

Inputs: the paired analysis of the fresh test read (docs/workshop_results/paired.json), the calibration summary (docs/stage1_evidence/issue-98/calibration_summary.csv),
and the archived recompute output (docs/stage1_evidence/diagnostics/recompute_output.txt; one JSON object per line, pipe A = standard Pythia, B = deduped).
No value is typed by hand.  Usage: python analysis/workshop_numbers.py --out paper/stage1_numbers.tex
"""
import argparse, csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # so `analysis.workshop_tables` imports when this file is run as a script


def f3(x: float) -> str:
    return f"{x:.3f}"


def s3(x: float) -> str:
    return ("+" if x >= 0 else "\\ensuremath{-}") + f"{abs(x):.3f}"


def ci(lo: float, hi: float) -> str:
    return f"[{s3(lo)}, {s3(hi)}]"


def build(paired: Path, cells: Path, archived: Path) -> dict[str, str]:
    v: dict[str, str] = {}
    p = json.loads(paired.read_text())
    o = p["overall"]
    v["fresh-n"] = str(o["n_records"]); v["fresh-docs"] = str(o["n_documents"]); v["fresh-B"] = f"{o['B']:,}".replace(",", "{,}"); v["fresh-tau"] = str(p["tau_star"])
    for k in ("single", "shared", "separate"):
        v[f"fresh-{k}"] = f3(o[f"auroc_{k}"]["point"]); v[f"fresh-{k}-ci"] = f"[{f3(o[f'auroc_{k}']['ci_lo'])}, {f3(o[f'auroc_{k}']['ci_hi'])}]"
    for k, name in (("shared_minus_separate", "shsep"), ("shared_minus_single", "shsin"), ("separate_minus_single", "sesin")):
        v[f"fresh-{name}"] = s3(o[k]["point"]); v[f"fresh-{name}-ci"] = ci(o[k]["ci_lo"], o[k]["ci_hi"])
    for sk, s in p["strata"].items():
        key = sk.replace("=", "-").replace("_", "")
        v[f"st-{key}-n"] = str(s["n_records"])
        for k in ("single", "shared", "separate"):
            v[f"st-{key}-{k}"] = f3(s[f"auroc_{k}"]["point"])
        v[f"st-{key}-shsep"] = s3(s["shared_minus_separate"]["point"]); v[f"st-{key}-shsep-ci"] = ci(s["shared_minus_separate"]["ci_lo"], s["shared_minus_separate"]["ci_hi"])
        v[f"st-{key}-shsin"] = s3(s["shared_minus_single"]["point"]); v[f"st-{key}-shsin-ci"] = ci(s["shared_minus_single"]["ci_lo"], s["shared_minus_single"]["ci_hi"])
    for line in archived.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d["beh"] != "structural":
            continue
        tag = {"A": "std", "B": "dd"}[d["pipe"]]
        a = d["L8_test_auroc_selected"]
        v[f"arch-{tag}-single"] = f3(a[f"single_tau_{d['tau*']['L8']}"]); v[f"arch-{tag}-separate"] = f3(a["window_untied_K_4"]); v[f"arch-{tag}-shared"] = f3(a["window_tied_K_4"])
        lo, hi = d["S_CI_mine"]                                     # S = separate minus shared
        v[f"arch-{tag}-shsep"] = s3(-d["S_mine"]); v[f"arch-{tag}-shsep-ci"] = ci(-hi, -lo)
        v[f"arch-{tag}-G"] = s3(d["G_mine"]); v[f"arch-{tag}-G-ci"] = ci(*d["G_CI_mine"])
        v[f"arch-{tag}-n"] = str(d["n"]); v[f"arch-{tag}-shsin"] = s3(a["window_tied_K_4"] - a[f"single_tau_{d['tau*']['L8']}"])
    for r in csv.DictReader(cells.open()):
        gap = f"{float(r['target_gap']):g}".replace(".", "p")
        key = f"cal-{r['planting'].split()[0]}-{gap}"
        v[f"{key}-dirs"], v[f"{key}-reps"] = r["directions"], r["repeats"]
        for src, dst, fn in (("oracle_select_gap", "oracle", f3), ("G", "G", s3), ("shared_minus_separate", "shsep", s3)):
            v[f"{key}-{dst}"] = fn(float(r[src])) if r[src] else "n/a"
    return v


def extras(root: Path) -> dict[str, str]:
    """Behaviors, K and layer rows, near-duplicate check, select AUROCs, calibration direction extremes."""
    v: dict[str, str] = {}
    behaviors = json.loads((root / "docs/stage1_evidence/raw/gap_A_v1_20261109.json").read_text())["behaviors"]
    behaviors["axbench"] = json.loads((root / "docs/stage1_evidence/raw/axbench_control_v3_20261130.json").read_text())["result"]
    for name, b in behaviors.items():
        g, sec = b["primary_gap_G"], b["secondary_gap_S"]
        v[f"beh-{name}-n"] = str(b["n_test_records"]); v[f"beh-{name}-single"] = f3(b["select_best_single"])
        v[f"beh-{name}-G"] = s3(g["point_estimate"]); v[f"beh-{name}-G-ci"] = ci(g["ci_2_5"], g["ci_97_5"])
        v[f"beh-{name}-shsep"] = s3(-sec["point_estimate"]); v[f"beh-{name}-shsep-ci"] = ci(-sec["ci_97_5"], -sec["ci_2_5"])
    ax = behaviors["axbench"]
    for key, dst in (("D_L8", "dleight"), ("D_L0", "dzero")):
        v[f"beh-axbench-{dst}"] = s3(ax[key]["point_estimate"]); v[f"beh-axbench-{dst}-ci"] = ci(ax[key]["ci_2_5"], ax[key]["ci_97_5"])
    for r in csv.DictReader((root / "results/stage1/gap.csv").open()):
        if r["behavior"] == "structural":
            v[f"gap-L{r['layer']}-K{r['K']}"] = s3(float(r["G"])); v[f"gap-L{r['layer']}-K{r['K']}-ci"] = ci(float(r["ci_lo"]), float(r["ci_hi"]))
    nd = json.loads((root / "docs/stage1_evidence/issue-97/neardup.json").read_text())
    for key, dst in (("fresh_vs_archived", "arch"), ("fresh_test_vs_fresh_fit_select", "split")):
        v[f"nd-{dst}-max"] = f"{nd[key]['max_containment']:.2f}"; v[f"nd-{dst}-hits"] = str(nd[key]["hits_at_least_0.5"])
    w = nd["paired_without_hit_test_documents"]
    v["nd-dropped"] = str(w["test_documents_dropped"])
    v["nd-shsep"] = s3(w["shared_minus_separate"]["point"]); v["nd-shsep-ci"] = ci(w["shared_minus_separate"]["ci_lo"], w["shared_minus_separate"]["ci_hi"])
    sel = json.loads((root / "docs/stage1_evidence/issue-97/select_aurocs_by_tau.json").read_text())["auroc"]
    for tau, x in sel.items():
        v[f"sel-{tau}"] = f3(x)
    from analysis.workshop_tables import NULL, load_shards, summarise
    rows = summarise(load_shards(root))
    avg = [r for r in rows if r["planting"] == "avg"]
    v["cal-avg-mean-lo"] = s3(min(r["shared_minus_separate"] for r in avg)); v["cal-avg-mean-hi"] = s3(max(r["shared_minus_separate"] for r in avg))
    v["cal-avg-dir-max"] = s3(max(x for r in avg for x in r["_C_points"]))
    others = [x for r in rows if r["planting"] in (NULL, "twodir", "avgdir") for x in r["_C_points"]]
    assert max(others) < 0, "the section says every one-position, two-direction and fixed-direction value is negative"
    v["cal-other-dir-max"] = s3(max(others))
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default=str(ROOT / "docs/workshop_results/paired.json")); ap.add_argument("--cells", default=str(ROOT / "docs/stage1_evidence/issue-98/calibration_summary.csv"))
    ap.add_argument("--archived", default=str(ROOT / "docs/stage1_evidence/diagnostics/recompute_output.txt")); ap.add_argument("--out", default=str(ROOT / "paper/stage1_numbers.tex"))
    a = ap.parse_args()
    v = {**build(Path(a.paired), Path(a.cells), Path(a.archived)), **extras(ROOT)}
    lines = ["% generated by analysis/workshop_numbers.py; do not edit", "\\providecommand{\\val}[1]{\\csname val@#1\\endcsname}"]
    lines += [f"\\expandafter\\def\\csname val@{k}\\endcsname{{{x}}}" for k, x in sorted(v.items())]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {len(v)} values -> {a.out}")


if __name__ == "__main__":
    main()
