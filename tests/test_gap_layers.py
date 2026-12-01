"""#12/#13: the descriptive layer profile of the gap goes through gap.py's own bootstrap.

Known answer: asking for layer L8 gives exactly what gap.bootstrap_gap_single_behavior gives for the same saved scores; a gain planted only in
layer L4's window probe shows up as G > 0 at L4 and not at L8.  Must fail: a layer missing from the saved metadata is refused.
"""

from __future__ import annotations

import numpy as np
import pytest

from stsae.measure.gap import bootstrap_gap_single_behavior
from stsae.measure.gap_layers import layer_gap

B, SEED = 300, 11
PROBES = ["window_untied_K_4", "window_tied_K_4", "control_K_4", "single_tau_0", "single_tau_1", "single_tau_2", "single_tau_3"]


def _meta(gain_at=("L4",)):
    rng = np.random.RandomState(0)
    n_clusters, per = 50, 10
    n = n_clusters * per
    y = np.tile([0, 1], n // 2)
    scores = {}
    for ly in ("L8", "L0", "L4"):
        single = y * 0.8 + rng.randn(n)
        s = {f"single_tau_{t}": (single if t == 0 else y * 0.5 + rng.randn(n)).tolist() for t in range(4)}
        s["control_K_4"] = rng.randn(n).tolist()
        s["window_untied_K_4"] = (y * (1.6 if ly in gain_at else 0.8) + rng.randn(n)).tolist() if ly != "L0" else single.tolist()
        s["window_tied_K_4"] = s["window_untied_K_4"]
        scores[ly] = s
    per_layer = lambda v: {ly: {p: v for p in PROBES} for ly in scores}            # noqa: E731
    return {"y": y.tolist(), "cluster": np.repeat(np.arange(n_clusters), per).tolist(), "scores": scores,
            "tau_star": {ly: 0 for ly in scores}, "confirmatory": per_layer(True), "probe_type": {ly: {p: "single" for p in PROBES} for ly in scores},
            "converged": per_layer(True), "c_at_edge": per_layer(False),
            "select_aurocs": {ly: {f"single_tau_{t}": 0.7 for t in range(4)} for ly in scores}}


def test_layer_l8_equals_a_direct_gap_call():
    m = _meta()
    got = layer_gap(m, "structural", "L8", B, SEED)
    ly = lambda k: {"L8": m[k]["L8"], "L0": m[k]["L0"]}                              # noqa: E731
    want = bootstrap_gap_single_behavior(
        y=np.asarray(m["y"]), clusters=np.asarray(m["cluster"], dtype=object), scores_L8=m["scores"]["L8"], scores_L0=m["scores"]["L0"],
        tau_star_L8=0, tau_star_L0=0, behavior="structural", B=B, seed=SEED, select_best_single=0.7,
        confirmatory_flags=ly("confirmatory"), probe_types=ly("probe_type"), converged_flags=ly("converged"), c_at_edge_flags=ly("c_at_edge"))
    assert got["primary_gap_G"] == want["primary_gap_G"] and got["D_L8"] == want["D_L8"] and got["secondary_gap_S"] == want["secondary_gap_S"]


def test_gain_planted_in_one_layer_shows_up_only_there():
    m = _meta(gain_at=("L4",))
    g4, g8 = (layer_gap(m, "structural", ly, B, SEED)["primary_gap_G"] for ly in ("L4", "L8"))
    assert g4["point_estimate"] > 0.05 and g4["ci_2_5"] > 0
    assert abs(g8["point_estimate"]) < 0.05


def test_must_fail_missing_layer_is_refused():
    with pytest.raises(ValueError, match="L11"):
        layer_gap(_meta(), "structural", "L11", B, SEED)
