"""Saved ``gap.py`` output (the JSON from ``analyze_gap``) -> rows of ``results/stage1/gap.csv`` (#12, #13).

No metric is recomputed here: every number is copied from the JSON, and the exclusion rule is ``gap.verdict``'s own
(``exclusion_text``).  One row per behavior at layer 8 and ``gap.PRIMARY_K``.

shortcut: no layer-0 rows; G and S are not defined at layer 0 and the JSON holds only ``D_L0``; upgrade: re-run ``analyze_gap`` on the saved run dirs.
shortcut: only the confirmatory behaviors get a row; langswitch (reported "for information", PREREGISTRATION.md section 2) has no verdict value in
          SCHEMA.md's four (supported / not supported / inconclusive / excluded); upgrade: add a value there with the schema owner, then drop the filter.
shortcut: ``verdict`` per behavior is excluded (``gap.verdict``'s exclusion_text) / supported (G passed) / else the family status.
shortcut: only the primary K is present, because the JSON carries G only at ``PRIMARY_K``; the K sweep needs ``analyze_gap`` re-run on the saved run dirs.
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
    ap.add_argument("--out", default="results/stage1/gap.csv")
    a = ap.parse_args()
    rows = rows_from_json(a.json, a.git_sha)
    write_csv(rows, a.out)
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
