"""Saved ``gap.py`` output (the JSON from ``analyze_gap``) -> rows of ``results/stage1/gap.csv`` (#12, #13).

No metric is recomputed here: every number is copied from the JSON, and the exclusion rule is ``gap.verdict``'s own
(``exclusion_text``).  One row per behavior at layer 8 and ``gap.PRIMARY_K``.

shortcut: no layer-0 rows; G and S are not defined at layer 0 and the JSON holds only ``D_L0``; upgrade: re-run ``analyze_gap`` on the saved run dirs.
shortcut: only the confirmatory behaviors get a row; langswitch (reported "for information", PREREGISTRATION.md section 2) has no verdict value in
          SCHEMA.md's four (supported / not supported / inconclusive / excluded); upgrade: add a value there with the schema owner, then drop the filter.
shortcut: ``verdict`` per behavior is excluded (``gap.verdict``'s exclusion_text) / supported (G passed) / else the family status.
Other rows: K = 2, 6, 8 at layer 8 come from the saved BH reader output (``rows_from_bh``; its frozen family has m = 6, so ``n_tests`` = 6 and the
p-value is the uncorrected ``raw_p``; the BH q stays in that JSON, never in ``holm_p``); layers 4 and 11 at K = 4 come from ``gap_layers`` (``rows_from_layers``,
descriptive: no p-value).  Neither set has a verdict (PREREGISTRATION.md section 2: descriptive, no threshold).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from stsae.measure.gap import PRIMARY_K, VerdictConfig

COLUMNS = ["behavior", "layer", "K", "G", "S", "D_L8", "select_best_single", "ci_lo", "ci_hi", "raw_p", "holm_p",
           "n_bootstrap", "verdict", "git_sha", "seed", "n_tests"]


def rows_from_json(path: str | Path, git_sha: str, cfg: VerdictConfig = VerdictConfig()) -> list[dict]:
    d = json.loads(Path(path).read_text())
    for k in ("B", "seed", "behaviors", "verdict"):
        if k not in d:
            raise ValueError(f"{path}: no {k!r}; is this an analyze_gap output?")
    conf = [b for b in cfg.confirmatory_behaviors if b in d["behaviors"]]
    excl, status = d["verdict"]["exclusion_text"], d["verdict"]["h1_status"]
    rows = []
    for b, e in d["behaviors"].items():
        if b not in conf:
            continue
        g = e["primary_gap_G"]
        if b in excl:
            v = "excluded"
        elif g["passed"]:
            v = "supported"
        else:
            v = status
        rows.append({"behavior": b, "layer": 8, "K": PRIMARY_K, "G": g["point_estimate"], "S": e["secondary_gap_S"]["point_estimate"],
                     "D_L8": e["D_L8"]["point_estimate"], "select_best_single": e["select_best_single"],
                     "ci_lo": g["ci_2_5"], "ci_hi": g["ci_97_5"], "raw_p": g["raw_p"], "holm_p": g["holm_p"],
                     "n_bootstrap": d["B"], "verdict": v, "git_sha": git_sha, "seed": d["seed"],
                     "n_tests": len(conf)})
    check_unique(rows)
    return rows


def rows_from_bh(path: str | Path, base_rows: list[dict]) -> list[dict]:
    """The saved ``bh_report`` output -> gap.csv rows for G at K = 2, 6, 8 at layer 8.  S is only defined at K = 4 (blank); D_L8 = G for structural."""
    d = json.loads(Path(path).read_text())
    sel = {r["behavior"]: r["select_best_single"] for r in base_rows}
    rows = []
    for f in d["family_results"]:
        b = f["behavior"]
        rows.append({"behavior": b, "layer": 8, "K": int(f["label"].split("_K")[1]), "G": f["point"], "S": None, "D_L8": f["point"] if b == "structural" else None,
                     "select_best_single": sel[b], "ci_lo": f["ci_2_5"], "ci_hi": f["ci_97_5"], "raw_p": f["p_value"], "holm_p": None,
                     "n_bootstrap": d["B"], "verdict": None, "git_sha": d["git_head"][:7], "seed": d["seed"], "n_tests": d["m"]})
    return rows


def rows_from_layers(path: str | Path, git_sha: str, layers: tuple[str, ...] = ("L4", "L11")) -> list[dict]:
    """The saved ``gap_layers`` output -> descriptive gap.csv rows at K = PRIMARY_K for the given layers (no p-value, no verdict)."""
    d = json.loads(Path(path).read_text())
    return [{"behavior": b, "layer": int(ly[1:]), "K": PRIMARY_K, "G": x["G"], "S": x["S"], "D_L8": x["D_L8"], "select_best_single": x["select_best_single"],
             "ci_lo": x["ci_2_5"], "ci_hi": x["ci_97_5"], "raw_p": None, "holm_p": None, "n_bootstrap": d["B"], "verdict": None,
             "git_sha": git_sha, "seed": d["seed"], "n_tests": None}
            for b, e in d["behaviors"].items() for ly in layers for x in [e[ly]]]


def check_unique(rows: list[dict]) -> None:
    """One row per (behavior, layer, K, seed): rows of two model variants would collide here, so they are not combined."""
    keys = [(r["behavior"], r["layer"], r["K"], r["seed"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate (behavior, layer, K, seed) rows: {keys}")


def write_csv(rows: list[dict], out: str | Path) -> None:
    with Path(out).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else (f"{v:.6g}" if isinstance(v, float) else v)) for k, v in r.items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="saved analyze_gap output")
    ap.add_argument("--git-sha", required=True, help="commit the run used (provenance; SCHEMA.md requires it)")
    ap.add_argument("--bh", help="saved bh_report output: adds G at K = 2, 6, 8 (layer 8)")
    ap.add_argument("--layers", help="saved gap_layers output: adds layers 4 and 11 at K = 4")
    ap.add_argument("--layers-git-sha", help="commit that holds gap_layers.py")
    ap.add_argument("--out", default="results/stage1/gap.csv")
    a = ap.parse_args()
    rows = rows_from_json(a.json, a.git_sha)
    if a.bh:
        rows += rows_from_bh(a.bh, rows)
    if a.layers:
        rows += rows_from_layers(a.layers, a.layers_git_sha)
    check_unique(rows)
    rows.sort(key=lambda r: (r["behavior"], r["layer"] != 8, r["layer"], r["K"]))
    write_csv(rows, a.out)
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
