"""#12 must-fail: a control probe scoring below the single probe at tau* is flagged (report-only, measure/control_check.py).

Must-fail: a control clearly weaker than the single probe sets the flag.  No flag: identical probes (difference exactly 0) and two probes of
equal strength with independent noise.  Pairing: the check's bootstrap differences use the same cluster draws as gap.py's, so its interval
equals the percentile interval of (control - single) recomputed from ``return_draws``.
"""

from __future__ import annotations

import numpy as np

from stsae.measure.control_check import control_minus_single
from stsae.measure.gap import bootstrap_gap_single_behavior, fast_auroc

P8 = ["window_untied_K_4", "window_tied_K_4", "control_K_4", "single_tau_0"]
P0 = ["window_untied_K_4", "control_K_4", "single_tau_0"]
B, SEED = 400, 7


def _data(s_ctrl, s_single, seed=3):
    rng = np.random.RandomState(seed)
    n_clusters, per = 60, 10
    n = n_clusters * per
    y = np.tile([0, 1], n // 2)
    return y, np.repeat(np.arange(n_clusters), per), y * 1.2 + rng.randn(n), s_ctrl(y, rng, n), s_single(y, rng, n)


def test_must_fail_control_clearly_below_single_is_flagged():
    y, c, _, ctrl, single = _data(lambda y, r, n: r.randn(n), lambda y, r, n: y * 1.5 + r.randn(n))
    out = control_minus_single(y, c, ctrl, single, B, SEED)
    assert out["control_below_single"] is True and out["ci_97_5"] < 0


def test_no_flag_for_identical_or_equal_strength_probes():
    y, c, _, ctrl, _ = _data(lambda y, r, n: y * 1.0 + r.randn(n), lambda y, r, n: y)
    same = control_minus_single(y, c, ctrl, ctrl, B, SEED)
    assert same["control_below_single"] is False and same["point_estimate"] == 0.0 and same["ci_97_5"] == 0.0
    y, c, _, ctrl, single = _data(lambda y, r, n: y * 1.0 + r.randn(n), lambda y, r, n: y * 1.0 + r.randn(n))
    assert control_minus_single(y, c, ctrl, single, B, SEED)["control_below_single"] is False


def test_same_cluster_draws_as_gap_py():
    y, c, s_win, ctrl, single = _data(lambda y, r, n: r.randn(n), lambda y, r, n: y * 1.5 + r.randn(n))
    res = bootstrap_gap_single_behavior(
        y=y, clusters=c,
        scores_L8={"window_untied_K_4": s_win.tolist(), "window_tied_K_4": s_win.tolist(), "single_tau_0": single.tolist(), "control_K_4": ctrl.tolist()},
        scores_L0={"window_untied_K_4": s_win.tolist(), "single_tau_0": single.tolist(), "control_K_4": ctrl.tolist()},
        tau_star_L8=0, tau_star_L0=0, behavior="structural", B=B, seed=SEED, select_best_single=0.75, return_draws=True,
        converged_flags={"L8": {p: True for p in P8}, "L0": {p: True for p in P0}},
        c_at_edge_flags={"L8": {p: False for p in P8}, "L0": {p: False for p in P0}},
    )
    idx_of = {k: np.where(c == k)[0] for k in np.unique(c)}
    diffs = []
    for draw in res["draw_log"]:
        idx = np.concatenate([idx_of[k] for k in draw])
        if y[idx].sum() in (0, len(idx)):
            continue
        diffs.append(fast_auroc(y[idx], ctrl[idx]) - fast_auroc(y[idx], single[idx]))
    out = control_minus_single(y, c, ctrl, single, B, SEED)
    assert out["ci_2_5"] == float(np.percentile(diffs, 2.5)) and out["ci_97_5"] == float(np.percentile(diffs, 97.5))
