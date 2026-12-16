"""Every number in report/stage1.tex comes from here: reads the saved artifacts and writes report/stage1_numbers.tex, one \\val{key} macro per number.

Inputs: the paired analysis of the fresh test read (docs/workshop_results/paired.json), the calibration summary (docs/stage1_evidence/issue-98/calibration_summary.csv),
and the archived recompute output (docs/stage1_evidence/diagnostics/recompute_output.txt; one JSON object per line, pipe A = standard Pythia, B = deduped).
No value is typed by hand.  Usage: python analysis/workshop_numbers.py --out report/stage1_numbers.tex
"""
import argparse, csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # so `analysis.workshop_tables` imports when this file is run as a script
from analysis.workshop_tables import CALIB, NULL, headline_shards, shared_minus_separate, summarise  # noqa: E402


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
        v[f"arch-{tag}-shsep"] = s3(shared_minus_separate(d["S_mine"], a["window_tied_K_4"], a["window_untied_K_4"]))
        v[f"arch-{tag}-shsep-ci"] = ci(shared_minus_separate(hi), shared_minus_separate(lo))
        v[f"arch-{tag}-G"] = s3(d["G_mine"]); v[f"arch-{tag}-G-ci"] = ci(*d["G_CI_mine"])
        v[f"arch-{tag}-n"] = str(d["n"]); v[f"arch-{tag}-shsin"] = s3(a["window_tied_K_4"] - a[f"single_tau_{d['tau*']['L8']}"])
    for r in csv.DictReader(cells.open()):
        gap = f"{float(r['target_gap']):g}".replace(".", "p")
        key = f"cal-{r['planting'].split()[0]}-{gap}"
        v[f"{key}-dirs"], v[f"{key}-reps"] = r["directions"], r["repeats"]
        for src, dst, fn in (("oracle_select_gap", "oracle", f3), ("G", "G", s3), ("shared_minus_separate", "shsep", s3)):
            v[f"{key}-{dst}"] = fn(float(r[src])) if r[src] else "n/a"
    return v


def pct(x: float) -> str:
    return s3(100 * x)


def token_order(root: Path) -> dict[str, str]:
    """#16: the pre-registered go/no-go and its failed no-structure calibration (C1)."""
    rows = list(csv.DictReader((root / "results/stage1/epiplexity.csv").open()))
    assert {r["decision"] for r in rows} == {"go"}, "the section says the decision was go"
    cal = json.loads((root / "docs/epiplexity_calibration_results.json").read_text())["c2"]["c1"]
    return {"epi-seeds": str(len(rows)), "epi-rho": f3(sum(float(r["rho"]) for r in rows) / len(rows)),
            "epi-ci": f"[{f3(float(rows[0]['ci_lo']))}, {f3(float(rows[0]['ci_hi']))}]",
            "epi-null-rho": f3(sum(r["rho"] for r in cal) / len(cal))}


def context_correction(root: Path) -> dict[str, str]:
    """#15: percent of the SAE's reconstruction error removed by past codes, standard (std) and deduplicated (dd) model."""
    rows = {(r["run_id"], r["variant"], int(r["lag"])): r for r in csv.DictReader((root / "results/stage1/context_correction.csv").open())}
    v: dict[str, str] = {}
    for tag, run in (("std", "bt16k-batchtopk-s0-b500M"), ("dd", "bt16k-batchtopk-s0-b500M-dd")):
        def put(key, variant, lag):
            r = rows[run, variant, lag]
            v[f"ctx-{tag}-{key}"] = pct(float(r["error_removed"]))
            v[f"ctx-{tag}-{key}-ci"] = f"[{pct(float(r['ci_lo']))}, {pct(float(r['ci_hi']))}]"
        for lag in (1, 32):
            put(f"same-{lag}", "diagonal - shuffled past", lag)
        put("raw-1", "diagonal", 1); put("shuf-1", "diagonal, shuffled past", 1)
        for lag in (1, 2, 4, 8):
            put(f"pd-{lag}", "pairs - diagonal_top", lag); put(f"joint-{lag}", "diagonal+pairs - diagonal+symmetric", lag)
            put(f"rand-{lag}", "pairs - random_pairs", lag)
            v[f"ctx-{tag}-n-{lag}"] = f"{int(rows[run, 'pairs', lag]['n_weights']):,}".replace(",", "{,}")
            # the section words these three signs; checked here so the prose cannot outlive the data
            assert float(rows[run, "pairs - diagonal_top", lag]["error_removed"]) < 0
            assert float(rows[run, "diagonal+pairs - diagonal+symmetric", lag]["error_removed"]) > 0
            assert float(rows[run, "pairs - random_pairs", lag]["error_removed"]) > 0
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
        v[f"beh-{name}-shsep"] = s3(shared_minus_separate(sec["point_estimate"]))
        v[f"beh-{name}-shsep-ci"] = ci(shared_minus_separate(sec["ci_97_5"]), shared_minus_separate(sec["ci_2_5"]))
        v[f"beh-{name}-tau"] = str(b["tau_star_L8"])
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
    self_check = nd["known_answer_archived_vs_itself"]
    assert self_check["cross_hit_documents_involving_test"] == 0, "the section says no near copy inside the original sample involves a test document"
    v["nd-orig-docs"] = str(self_check["documents_with_a_cross_hit"])
    rows = summarise(headline_shards(root)[0])
    avg = [r for r in rows if r["planting"] == "avg"]
    v["cal-avg-mean-lo"] = s3(min(r["shared_minus_separate"] for r in avg)); v["cal-avg-mean-hi"] = s3(max(r["shared_minus_separate"] for r in avg))
    v["cal-avg-dir-max"] = s3(max(x for r in avg for x in r["_C_points"]))
    others = [x for r in rows if r["planting"] in (NULL, "twodir", "avgdir") for x in r["_C_points"]]
    assert max(others) < 0, "the section says every one-position, two-direction and fixed-direction value is negative"
    v["cal-other-dir-max"] = s3(max(others))
    # claims the section words as "exceeds" / "one of its four": checked here so the prose cannot outlive the data
    paired = json.loads((root / "docs/workshop_results/paired.json").read_text())["overall"]
    arch = {d["pipe"]: d for d in map(json.loads, (root / "docs/stage1_evidence/diagnostics/recompute_output.txt").read_text().splitlines()) if d["beh"] == "structural"}
    au = [d["L8_test_auroc_selected"] for d in arch.values()]
    real = [paired["shared_minus_separate"]["point"]] + [shared_minus_separate(shared=a["window_tied_K_4"], separate=a["window_untied_K_4"]) for a in au]
    xor = [x for r in rows if r["planting"] == "xor" for x in r["_C_points"]]
    assert len(xor) == 4 and sum(x > max(real) for x in xor) == 1 and max(r["shared_minus_separate"] for r in rows) < min(real)
    v["cal-xor-dir-max"] = s3(max(xor))
    shsin = [paired["shared_minus_single"]["point"]] + [d["L8_test_auroc_selected"]["window_tied_K_4"] - d["L8_test_auroc_selected"][f"single_tau_{d['tau*']['L8']}"] for d in arch.values()]
    assert min(shsin) > 0.03 and paired["separate_minus_single"]["ci_lo"] < 0.03
    # class-mean direction, no planted gain, by number of fit records (n_fit 0 = the full fit split of 2,000)
    for n, key in ((500, "lc-500-G"), (1000, "lc-1000-G")):
        files = sorted((root / CALIB).parent.glob(f"lc_out/lc_avgdir_0_n{n}_s*.json"))
        assert len(files) == 2, files
        gaps = [r["G"] for f in files for r in json.loads(f.read_text())["reps"]]
        v[key] = s3(sum(gaps) / len(gaps))
    null_g = {r["planting"]: r["G"] for r in rows if r["target_gap"] == 0}
    assert null_g[NULL] < 0 and null_g["avgdir"] < 0
    assert not -0.027 <= null_g[NULL] <= -0.016, "the section says this acceptance check failed"
    return {**v, **token_order(root), **context_correction(root)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default=str(ROOT / "docs/workshop_results/paired.json")); ap.add_argument("--cells", default=str(ROOT / "docs/stage1_evidence/issue-98/calibration_summary.csv"))
    ap.add_argument("--archived", default=str(ROOT / "docs/stage1_evidence/diagnostics/recompute_output.txt")); ap.add_argument("--out", default=str(ROOT / "report/stage1_numbers.tex"))
    a = ap.parse_args()
    v = {**build(Path(a.paired), Path(a.cells), Path(a.archived)), **extras(ROOT)}
    lines = ["% generated by analysis/workshop_numbers.py; do not edit", "\\providecommand{\\val}[1]{\\csname val@#1\\endcsname}"]
    lines += [f"\\expandafter\\def\\csname val@{k}\\endcsname{{{x}}}" for k, x in sorted(v.items())]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {len(v)} values -> {a.out}")


if __name__ == "__main__":
    main()
