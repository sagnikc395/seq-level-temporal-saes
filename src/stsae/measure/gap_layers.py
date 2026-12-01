"""Descriptive layer profile of the gap: G at K = PRIMARY_K for a layer other than 8 (#12, #13).

No metric is reimplemented: layer ``ell``'s saved scores are passed to ``gap.bootstrap_gap_single_behavior`` as its "L8" sweep, with
layer 0 as its "L0" sweep, so the cluster draws, the max over (single, control) inside every resample, and the entities rule
(G = D_ell - D_L0; structural: D_L0 := 0) are gap.py's own.  tau* is the layer's own (chosen on the select split) and
``select_best_single`` is that layer's select-split maximum over single_tau_0..3, as ``analyze_metadata`` does for layer 8.
Layer 0 is the sanity layer, not a row.  Descriptive: no p-value, no verdict, never in the BH family (PREREGISTRATION.md sections 2, 7.4).
Tested against the real saved scores by calling it with layer "L8" and comparing every field with the committed gap JSON.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from stsae.measure.gap import CONFIRMATORY_TAU_MAX, bootstrap_gap_single_behavior


def layer_gap(meta: dict, behavior: str, layer: str, B: int, seed: int) -> dict[str, Any]:
    """One behavior's ``test_metadata.json`` -> gap.py's result dict with ``layer`` standing in for L8."""
    for key in ("scores", "tau_star", "confirmatory", "probe_type", "converged", "c_at_edge", "select_aurocs"):
        for ly in (layer, "L0"):
            if ly not in meta.get(key, {}):
                raise ValueError(f"{behavior}: test_metadata has no {key!r} for layer {ly!r}")
    sel = meta["select_aurocs"][layer]
    best_single = max(float(sel[f"single_tau_{t}"]) for t in range(CONFIRMATORY_TAU_MAX + 1))
    pick = lambda key: {"L8": meta[key][layer], "L0": meta[key]["L0"]}          # noqa: E731
    return bootstrap_gap_single_behavior(
        y=np.asarray(meta["y"], dtype=np.int64), clusters=np.asarray(meta["cluster"], dtype=object),
        scores_L8=meta["scores"][layer], scores_L0=meta["scores"]["L0"],
        tau_star_L8=int(meta["tau_star"][layer]), tau_star_L0=int(meta["tau_star"]["L0"]),
        behavior=behavior, B=B, seed=seed, select_best_single=best_single,
        confirmatory_flags=pick("confirmatory"), probe_types=pick("probe_type"),
        converged_flags=pick("converged"), c_at_edge_flags=pick("c_at_edge"),
    )
