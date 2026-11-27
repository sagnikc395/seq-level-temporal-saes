"""Control probe vs single probe (#12 must-fail), report-only.

The matched control reads the single position plus K-1 positions from an unrelated document, so it has more inputs and should not score
lower.  The flag fires when the 97.5% bound of the paired cluster-bootstrap difference ``AUROC(control_K_4) - AUROC(single_tau*)`` at layer 8
is below 0.  A point-estimate rule would fire by chance when the extra positions carry no signal.

It lives outside ``gap.py`` because ``tests/test_run_behavior.py`` pins that file's sha256.  It reproduces gap.py's cluster draws exactly
(``RandomState(seed)``, one ``choice`` of the sorted unique clusters per replicate, single-class replicates skipped without drawing),
so the difference is paired with G's resamples; tests/test_gap_control_flag.py checks that against ``return_draws``.
It feeds no verdict rule.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from stsae.measure.gap import PRIMARY_K, fast_auroc


def control_minus_single(y, clusters, s_ctrl, s_single, B: int, seed: int) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    clusters = np.asarray(clusters, dtype=object)
    s_ctrl, s_single = np.asarray(s_ctrl, dtype=np.float64), np.asarray(s_single, dtype=np.float64)
    uc = np.unique(clusters)
    uc.sort()
    idx_of = {c: np.where(clusters == c)[0] for c in uc}
    rng = np.random.RandomState(seed)
    diffs, skipped = [], 0
    for _ in range(B):
        draw = rng.choice(uc, size=len(uc), replace=True)
        idx = np.concatenate([idx_of[c] for c in draw])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            skipped += 1
            continue
        diffs.append(fast_auroc(yb, s_ctrl[idx]) - fast_auroc(yb, s_single[idx]))
    if not diffs:
        raise RuntimeError("every bootstrap replicate was single-class")
    d = np.asarray(diffs)
    hi = float(np.percentile(d, 97.5))
    return {"point_estimate": float(fast_auroc(y, s_ctrl) - fast_auroc(y, s_single)), "ci_2_5": float(np.percentile(d, 2.5)),
            "ci_97_5": hi, "control_below_single": bool(hi < 0), "B": B, "seed": seed, "skipped": skipped}


def from_metadata(meta: dict, B: int, seed: int) -> dict[str, Any]:
    """One behavior's ``test_metadata.json`` -> the check at layer 8, K = gap.PRIMARY_K, against single_tau at tau*_L8."""
    s8 = meta["scores"]["L8"]
    return control_minus_single(meta["y"], meta["cluster"], s8[f"control_K_{PRIMARY_K}"], s8[f"single_tau_{int(meta['tau_star']['L8'])}"], B, seed)
