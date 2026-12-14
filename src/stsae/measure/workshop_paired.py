"""Paired analysis for the workshop replication (docs/workshop_analysis_freeze_draft.md).

Input: ``test_metadata.json`` written by ``probes.score_test`` (per-record test scores for every probe, keyed by record_key) and the fresh data JSONL.
Readers: the single-position probe at tau* (from the metadata), the shared-weight (``window_tied_K_4``) and separate-weight (``window_untied_K_4``) readers.
Contrasts: primary = AUROC(shared) - AUROC(separate); secondary = shared - single and separate - single.
Uncertainty: percentile 95% interval from B paired draws that resample SOURCE DOCUMENTS with replacement; both members of a pair and every reader's score
for a record stay together, so every reader is evaluated on the same resampled records in each draw.  Strata (delimiter type; distance from candidate
closer to readout t - c in bins 8-15, 16-23, 24-38) reuse the same predictions and resample the documents inside the stratum; sparse strata are descriptive.
An interval that spans zero is inconclusive about superiority.  No threshold or verdict is applied here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

B_DEFAULT = 10_000
SEED_DEFAULT = 42
DIST_BINS = ((8, 15), (16, 23), (24, 38))
SPARSE_BELOW = 150            # records; a stratum smaller than this is reported descriptively


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties."""
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def readers_from_metadata(meta: dict, sweep: str = "hook9") -> dict[str, np.ndarray]:
    tau = meta["tau_star"][sweep]
    sc = meta["scores"][sweep]
    names = {"single": f"single_tau_{tau}", "shared": "window_tied_K_4", "separate": "window_untied_K_4"}
    missing = [n for n in names.values() if n not in sc]
    if missing:
        raise KeyError(f"probes missing from test metadata: {missing}")
    return {k: np.asarray(sc[v], dtype=float) for k, v in names.items()}


def contrasts(y: np.ndarray, r: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, float]:
    a = {k: auroc(y[idx], v[idx]) for k, v in r.items()}
    return {**{f"auroc_{k}": v for k, v in a.items()},
            "shared_minus_separate": a["shared"] - a["separate"],
            "shared_minus_single": a["shared"] - a["single"],
            "separate_minus_single": a["separate"] - a["single"]}


def bootstrap(y: np.ndarray, r: dict[str, np.ndarray], cluster: np.ndarray, idx: np.ndarray, B: int, seed: int) -> dict:
    """Point estimates on ``idx`` plus percentile 95% intervals from B paired document resamples inside ``idx``."""
    point = contrasts(y, r, idx)
    groups: dict[str, list[int]] = {}
    for i in idx:
        groups.setdefault(str(cluster[i]), []).append(int(i))
    members = [np.asarray(v) for v in groups.values()]
    # added after the test read (#97): refuse record-level or unpaired resampling. Runs before any random draw, so results are unchanged.
    for g, m in zip(groups, members):
        if 2 * int(y[m].sum()) != len(m):
            raise ValueError(f"document {g!r} has unequal label counts; resample whole documents, not records")
    rng = np.random.default_rng(seed)
    draws = {k: np.empty(B) for k in point}
    for b in range(B):
        pick = rng.integers(0, len(members), len(members))
        d = contrasts(y, r, np.concatenate([members[j] for j in pick]))
        for k in draws:
            draws[k][b] = d[k]
    out = {"n_records": int(len(idx)), "n_documents": len(members), "B": B, "seed": seed, "sparse": bool(len(idx) < SPARSE_BELOW)}
    for k, v in point.items():
        lo, hi = np.nanpercentile(draws[k], [2.5, 97.5])
        out[k] = {"point": float(v), "ci_lo": float(lo), "ci_hi": float(hi)}
    return out


def analyse(meta_path: str | Path, data_path: str | Path, B: int = B_DEFAULT, seed: int = SEED_DEFAULT, sweep: str = "hook9") -> dict:
    meta = json.loads(Path(meta_path).read_text())
    rec = {}
    for line in Path(data_path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            rec[f"struct_{d['pair_id']}_{int(bool(d['label']))}"] = d
    keys = meta["record_key"]
    if any(k not in rec for k in keys):
        raise KeyError("test record keys not found in the data file")
    y = np.asarray(meta["y"], dtype=int)
    if any(int(k.rsplit("_", 1)[1]) != v for k, v in zip(keys, y)):
        raise ValueError("a saved label disagrees with the label in its record key")
    cluster = np.asarray(meta["cluster"])
    r = readers_from_metadata(meta, sweep)
    sub = np.asarray([rec[k]["sub_behavior"] for k in keys])
    dist = np.asarray([int(rec[k]["t"]) - int(rec[k]["c"]) for k in keys])
    allidx = np.arange(len(y))
    res = {"tau_star": meta["tau_star"][sweep], "chosen_C": meta["chosen_C"][sweep], "converged": meta["converged"][sweep],
           "overall": bootstrap(y, r, cluster, allidx, B, seed), "strata": {}}
    for s in sorted(set(sub)):
        res["strata"][f"delimiter={s}"] = bootstrap(y, r, cluster, allidx[sub == s], B, seed)
    for lo, hi in DIST_BINS:
        m = (dist >= lo) & (dist <= hi)
        if m.sum():
            res["strata"][f"distance={lo}-{hi}"] = bootstrap(y, r, cluster, allidx[m], B, seed)
    out_of_bins = int(((dist < DIST_BINS[0][0]) | (dist > DIST_BINS[-1][1])).sum())
    res["records_outside_distance_bins"] = out_of_bins
    return res


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True); ap.add_argument("--data-file", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=B_DEFAULT); ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    a = ap.parse_args()
    res = analyse(a.metadata, a.data_file, a.B, a.seed)
    Path(a.out).write_text(json.dumps(res, indent=1))
    o = res["overall"]
    for k in ("auroc_single", "auroc_shared", "auroc_separate", "shared_minus_separate", "shared_minus_single", "separate_minus_single"):
        print(f"{k:24s} {o[k]['point']:+.4f}  [{o[k]['ci_lo']:+.4f}, {o[k]['ci_hi']:+.4f}]")
    print(f"records {o['n_records']} documents {o['n_documents']} tau*={res['tau_star']} wrote {a.out}")


if __name__ == "__main__":
    main()
