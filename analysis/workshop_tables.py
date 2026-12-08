"""#98 calibration summary and #99 main table, calibration figure and pair illustration, from committed artifacts only.

Rules: docs/stage1_evidence/rules_97_98.md. Every shared-minus-separate value goes through shared_minus_separate(), the one place where a stored
S (= separate minus shared) changes sign. Usage: python analysis/workshop_tables.py [--rerun CHECK.json] [--root .]
"""
import argparse, collections, csv, json, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALIB = "docs/stage1_evidence/diagnostics/calib_out"
NEWER = {"calib_B_avg_0_s1.json", "calib_B_avg_0.015_s1.json", "calib_B_twodir_0.015_s1.json"}        # run 2026-11-29; the rest 2026-11-11
EXCLUDED = {"calib_B_twodir_0_s0.json": "identical to calib_B_avg_0_s0.json (one run, not two)",
            "calib_B_twodir_0.03.json": "1 repeat, older schema (not committed)", "calib_B_twodir_0.03_s99.json": "2 repeats, test shard (not committed)"}
NULL = "one position"                       # the avg and twodir plants at gap 0: signal at one position, no window gain
REVISIONS = {"standard": "pythia-160m @ 50f5173d", "deduped": "pythia-160m-deduped @ 582159a2"}


def shared_minus_separate(S: float | None = None, shared: float | None = None, separate: float | None = None) -> float:
    """The displayed contrast. From AUROCs when both are given; a stored S must then agree with it as -S, or this refuses."""
    if shared is None or separate is None:
        return -S
    value = shared - separate
    if S is not None and abs(value + S) > 5e-4:
        raise ValueError(f"stored S {S} is not separate minus shared (AUROCs give shared - separate = {value}); check the sign")
    return value


def refuse_fixture(path: Path) -> Path:
    if any(p.startswith("dummy-") for p in Path(path).parts):
        raise ValueError(f"{path} is a fixture run, not a result")
    return Path(path)


# ---------------------------------------------------------------- #98
def load_shards(root: Path) -> dict[str, dict]:
    shards = {}
    for f in sorted((root / CALIB).glob("calib_B_*.json")):
        d = json.loads(refuse_fixture(f).read_text())
        a = d["args"]
        if f.name == "calib_B_twodir_0_s0.json":
            twin = json.loads((f.parent / "calib_B_avg_0_s0.json").read_text())
            assert [(r["G"], r["S"]) for r in d["reps"]] == [(r["G"], r["S"]) for r in twin["reps"]], "the two gap-0 runs are no longer identical"
            continue
        if f.name in EXCLUDED:
            continue
        assert a["reps"] == 16 and a.get("n_fit", 0) == 0 and all("oracle_select_gap" in r for r in d["reps"]), f"{f.name} fails the inclusion rule"
        shards[f.name] = d
    return shards


def cell_of(d: dict) -> tuple[str, float]:
    t, g = d["args"]["type"], float(d["args"]["target_gap"])
    return (NULL, 0.0) if g == 0 and t in ("avg", "twodir") else (t, g)


def summarise(shards: dict[str, dict]) -> list[dict]:
    """One row per cell. Repeats are averaged within a planted direction first; avgdir has one fixed direction in every shard."""
    cells: dict = collections.defaultdict(list)
    for name, d in shards.items():
        cells[cell_of(d)].append((name, d))
    rows = []
    for (typ, gap), members in sorted(cells.items()):
        by_dir: dict = collections.defaultdict(list)
        for name, d in members:
            for r in d["reps"]:
                by_dir["fixed" if typ == "avgdir" else (name, r["dir"])].append((name, r))
        def per_dir(fn):
            return [st.mean(fn(r) for _, r in v) for v in by_dir.values()]
        G = per_dir(lambda r: r["G"])
        C = per_dir(lambda r: shared_minus_separate(r["S"], r["auroc"]["wt"], r["auroc"]["wu"]))
        reps = [r for _, d in members for r in d["reps"]]
        dirs = [x for _, d in members for x in d["dirs"]]
        per_shard = lambda fn: "; ".join(f"s{d['args']['shard']}={st.mean(fn(r) for r in d['reps']):+.4f}" for _, d in members)
        rows.append({"planting": typ, "target_gap": gap, "shards": len(members), "directions": len(by_dir), "repeats": len(reps),
                     "attainable": all(x["attainable"] for x in dirs), "nominal_gap": round(st.mean(x["nominal_gap"] for x in dirs), 4),
                     "oracle_select_gap": round(st.mean(per_dir(lambda r: r["oracle_select_gap"])), 4),
                     "converged_share": round(st.mean(all(r["converged"]) for r in reps), 3),
                     "G": round(st.mean(G), 4), "G_sd_directions": round(st.stdev(G), 4) if len(G) > 1 else "",
                     "G_by_shard": per_shard(lambda r: r["G"]),
                     "shared_minus_separate": round(st.mean(C), 4), "shsep_sd_directions": round(st.stdev(C), 4) if len(C) > 1 else "",
                     "shsep_by_shard": per_shard(lambda r: -r["S"]), "pass_p025_share": round(st.mean(bool(r["pass025"]) for r in reps), 3),
                     "_G_points": G, "_C_points": C})
    return rows


def check_archived(root: Path, shards: dict[str, dict]) -> int:
    """Known answer: the 2026-11-11 shards reproduce calib_summary.json."""
    raw: dict = collections.defaultdict(list)
    for name, d in shards.items():
        if name not in NEWER:
            raw[(d["args"]["type"], float(d["args"]["target_gap"]))] += d["reps"]
    raw[("twodir", 0.0)] = raw[("avg", 0.0)]
    summary = json.loads((root / CALIB / "calib_summary.json").read_text())
    for s in summary:
        reps = raw[(s["type"], float(s["target"]))]
        for key, field in (("mean_G", "G"), ("mean_S", "S"), ("oracle_select_gap", "oracle_select_gap")):
            got = st.mean(r[field] for r in reps)
            assert len(reps) == s["n"] and abs(got - s[key]) < 1e-9, f"{s['type']} {s['target']} {key}: {got} vs {s[key]}"
    return len(summary)


def rerun_matches(root: Path, rerun: Path) -> bool:
    old = json.loads((root / CALIB / "calib_B_avg_0_s0.json").read_text())["reps"][:2]
    new = json.loads(Path(rerun).read_text())["reps"]
    strip = lambda r: {k: v for k, v in r.items() if k != "sec"}
    return len(new) == 2 and [strip(r) for r in new] == [strip(r) for r in old]


def headline_shards(root: Path, rerun: Path | None = None) -> tuple[dict[str, dict], bool]:
    """The shards that may be quoted: the 2026-11-29 ones only if the avg_0_s0 rerun matched (rules_97_98.md). Every consumer goes through here."""
    shards = load_shards(root)
    newer_in = rerun_matches(root, rerun or root / "docs/stage1_evidence/issue-98/calib_check_avg_0_s0_r2.json")
    return (shards if newer_in else {k: v for k, v in shards.items() if k not in NEWER}), newer_in


# ---------------------------------------------------------------- #99
def main_table(root: Path) -> list[dict]:
    """Columns: original standard, original deduped, fresh deduped, AxBench control. Empty cells were not computed and are not filled in."""
    arch = {}
    for line in (root / "docs/stage1_evidence/diagnostics/recompute_output.txt").read_text().splitlines():
        d = json.loads(line)
        if d["beh"] == "structural":
            arch[d["pipe"]] = d
    fresh = json.loads((root / "docs/workshop_results/paired.json").read_text())["overall"]
    ax = json.loads((root / "docs/stage1_evidence/raw/axbench_control_v3_20261130.json").read_text())["result"]
    cols: dict[str, dict] = {}
    for pipe, name, model in (("A", "original_standard", "standard"), ("B", "original_deduped", "deduped")):
        d = arch[pipe]
        au = d["L8_test_auroc_selected"]
        single, shared, separate = au[f"single_tau_{d['tau*']['L8']}"], au["window_tied_K_4"], au["window_untied_K_4"]
        lo, hi = d["S_CI_mine"]
        cols[name] = {"model": REVISIONS[model], "records": d["n"], "documents": d["clusters"], "auroc_single": f"{single:.3f}", "auroc_shared": f"{shared:.3f}",
                      "auroc_separate": f"{separate:.3f}", "shared_minus_separate": f"{shared_minus_separate(d['S_mine'], shared, separate):+.4f}",
                      "shared_minus_separate_ci": f"[{shared_minus_separate(hi):+.4f}, {shared_minus_separate(lo):+.4f}]",
                      "shared_minus_single": f"{shared - single:+.4f}", "shared_minus_single_ci": "",
                      "separate_minus_single": "", "separate_minus_single_ci": "",
                      "G_registered": f"{d['G_mine']:+.4f}", "G_ci": f"[{d['G_CI_mine'][0]:+.4f}, {d['G_CI_mine'][1]:+.4f}]"}
    cell = lambda k: (f"{fresh[k]['point']:+.4f}", f"[{fresh[k]['ci_lo']:+.4f}, {fresh[k]['ci_hi']:+.4f}]")
    cols["fresh_deduped"] = {"model": REVISIONS["deduped"], "records": fresh["n_records"], "documents": fresh["n_documents"],
                             **{f"auroc_{k}": f"{fresh[f'auroc_{k}']['point']:.3f}" for k in ("single", "shared", "separate")},
                             **{n: v for k in ("shared_minus_separate", "shared_minus_single", "separate_minus_single") for n, v in zip((k, f"{k}_ci"), cell(k))},
                             "G_registered": "", "G_ci": ""}
    s, g = ax["secondary_gap_S"], ax["primary_gap_G"]
    cols["axbench_control"] = {"model": REVISIONS["standard"], "records": ax["n_test_records"], "documents": ax["n_test_clusters"],
                               "auroc_single": "", "auroc_shared": "", "auroc_separate": "",
                               "shared_minus_separate": f"{shared_minus_separate(s['point_estimate']):+.4f}",
                               "shared_minus_separate_ci": f"[{shared_minus_separate(s['ci_97_5']):+.4f}, {shared_minus_separate(s['ci_2_5']):+.4f}]",
                               "shared_minus_single": "", "shared_minus_single_ci": "", "separate_minus_single": "", "separate_minus_single_ci": "",
                               "G_registered": f"{g['point_estimate']:+.4f}", "G_ci": f"[{g['ci_2_5']:+.4f}, {g['ci_97_5']:+.4f}]"}
    keys = list(cols["fresh_deduped"])
    return [{"quantity": k, **{c: cols[c][k] for c in cols}} for k in keys]


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = [k for k in rows[0] if not k.startswith("_")]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def figure(rows: list[dict], real: dict[str, float], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {NULL: "one position,\nno window gain", "avg": "one direction,\nall positions", "twodir": "two directions,\ntwo positions", "avgdir": "fixed class\ndirection"}
    rows = [r for r in rows if r["planting"] in labels]
    rows.sort(key=lambda r: (list(labels).index(r["planting"]), r["target_gap"]))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, layout="constrained")
    for ax, key, title in ((axes[0], "_G_points", "G (separate-weight reader minus single)"), (axes[1], "_C_points", "shared minus separate (= -S)")):
        for x, r in enumerate(rows):
            ax.scatter([x] * len(r[key]), r[key], s=12, alpha=0.4, color="C0")
            ax.scatter([x], [st.mean(r[key])], s=46, marker="D", color="black", zorder=3)
        ax.axhline(0, color="grey", lw=0.8); ax.set_title(title, fontsize=10)
    for name, v, style in (("original sample", real["original"], ":"), ("fresh sample", real["fresh"], "--")):
        axes[1].axhline(v, color="C3", ls=style, lw=1, label=f"real data, {name} ({v:+.3f})")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].set_xticks(range(len(rows)), [f"{labels[r['planting']]}\n{r['target_gap']:g}" for r in rows], fontsize=7)
    fig.savefig(path, dpi=160, metadata={"Software": None})
    plt.close(fig)


def pair_markdown(pairs: dict) -> str:
    out = ["# Example pairs (selected by rule; illustrative, not typical)", ""]
    for name in ("success", "failure"):
        p = pairs[name]
        c = p["edit_c"] - p["opener_o"]
        out += [f"## {name}: test pair {p['pair_id']}, {p['sub_behavior']}, opener at {p['opener_o']}, edit at {p['edit_c']}, readout at {p['readout_t']}", ""]
        for key, label in (("open_label1", "open (label 1)"), ("closed_label0", "closed (label 0)")):
            toks = list(p[key]["tokens"])
            toks[c] = f"⟦{toks[c]}⟧"
            out += [f"**{label}**, shared-reader score {p[key]['score']:.3f}", "", "```", "".join(toks), "```", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT)); ap.add_argument("--rerun", default=None, help="calib.py output of the avg_0_s0 repeat-0,1 rerun")
    a = ap.parse_args()
    root = Path(a.root)
    shards = load_shards(root)
    n_known = check_archived(root, shards)
    quotable, newer_in = headline_shards(root, Path(a.rerun) if a.rerun else None)
    headline = summarise(quotable)
    archived = summarise({k: v for k, v in shards.items() if k not in NEWER})
    out98, out99 = root / "docs/stage1_evidence/issue-98", root / "docs/stage1_evidence/issue-99"
    out98.mkdir(parents=True, exist_ok=True); out99.mkdir(parents=True, exist_ok=True)
    write_csv(out98 / "calibration_summary.csv", headline)
    write_csv(out98 / "calibration_summary_nov11_only.csv", archived)
    table = main_table(root)
    write_csv(out99 / "main_table.csv", table)
    contrast = next(r for r in table if r["quantity"] == "shared_minus_separate")
    figure(headline, {"original": float(contrast["original_deduped"]), "fresh": float(contrast["fresh_deduped"])}, out99 / "calibration.png")
    pairs = json.loads((root / "docs/stage1_evidence/issue-97/pairs.json").read_text())
    (out99 / "pairs.md").write_text(pair_markdown(pairs))
    print(f"calib_summary.json reproduced for {n_known} cells; rerun matches archived: {newer_in}")
    for r in headline:
        print(f"{r['planting']:12s} {r['target_gap']:<6g} dirs {r['directions']:2d} reps {r['repeats']:3d} oracle {r['oracle_select_gap']:+.4f} G {r['G']:+.4f} shsep {r['shared_minus_separate']:+.4f} conv {r['converged_share']}")
    for r in table:
        print(f"{r['quantity']:26s} " + " | ".join(f"{str(v):20s}" for k, v in r.items() if k != "quantity"))


if __name__ == "__main__":
    main()
