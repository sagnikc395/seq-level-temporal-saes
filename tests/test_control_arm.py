"""#10: the AxBench control is scored with gap.py's own bootstrap, under the layer-0 rule fixed in PREREGISTRATION.md section 10.

Known answer: the governing rule reproduces gap.py called with the name "entities"; a planted window gain reads as *contaminated*, none as
*clean*; a probe at ceiling reads as *uninformative*.  Must fail: the name gap.py sees decides the layer-0 rule (an unknown name would silently
take D_L0 := 0), so the rule other than the pre-registered one is refused on the command line; a missing layer is refused.
"""

from __future__ import annotations

import numpy as np
import pytest

from stsae.measure.control_arm import GOVERNING_RULE, check_against, gap_from_metadata, main, read_control

B, SEED = 300, 11
PROBES = ["window_untied_K_4", "window_tied_K_4", "control_K_4", "single_tau_0", "single_tau_1", "single_tau_2", "single_tau_3"]


def _meta(gain=0.0, l0_gain=0.0, best=0.7):
    rng = np.random.RandomState(0)
    n_clusters, per = 500, 8
    n = n_clusters * per
    y = np.tile([0, 1], n // 2)
    scores = {}
    for ly, g in (("L8", gain), ("L0", l0_gain)):
        s = {f"single_tau_{t}": (y * 0.8 + rng.randn(n) if t == 0 else y * 0.5 + rng.randn(n)).tolist() for t in range(4)}
        s["control_K_4"] = rng.randn(n).tolist()
        s["window_untied_K_4"] = (y * (0.8 + g) + rng.randn(n)).tolist()
        s["window_tied_K_4"] = s["window_untied_K_4"]
        scores[ly] = s
    per_layer = lambda v: {ly: {p: v for p in PROBES} for ly in scores}             # noqa: E731
    return {"y": y.tolist(), "cluster": np.repeat(np.arange(n_clusters), per).tolist(), "scores": scores,
            "tau_star": {ly: 0 for ly in scores}, "confirmatory": per_layer(True), "probe_type": {ly: {p: "single" for p in PROBES} for ly in scores},
            "converged": per_layer(True), "c_at_edge": per_layer(False),
            "select_aurocs": {ly: {f"single_tau_{t}": best for t in range(4)} for ly in scores}}


def test_governing_rule_subtracts_layer_0_and_the_other_name_does_not():
    m = _meta(gain=0.0, l0_gain=0.8)                       # the window beats the singles only at layer 0 (token content)
    ent = gap_from_metadata(m, "entities", B, SEED, behavior="axbench")
    stru = gap_from_metadata(m, "structural", B, SEED, behavior="axbench")
    assert GOVERNING_RULE == "entities" and ent["behavior"] == "axbench"
    assert ent["primary_gap_G"]["point_estimate"] < stru["primary_gap_G"]["point_estimate"] - 0.03
    assert ent["D_L8"] == stru["D_L8"]                      # only the layer-0 term differs


def test_reading_clean_contaminated_uninformative():
    assert read_control(gap_from_metadata(_meta(gain=0.0), "entities", B, SEED)) == "clean"
    assert read_control(gap_from_metadata(_meta(gain=1.5), "entities", B, SEED)) == "contaminated"
    assert read_control(gap_from_metadata(_meta(best=0.98), "entities", B, SEED)) == "uninformative"
    assert read_control(gap_from_metadata(_meta(best=0.60), "entities", B, SEED)) == "uninformative"


@pytest.mark.parametrize("best, g, lo, hi, want", [
    (0.7, 0.02, -0.01, 0.05, "inconclusive"),        # not clean (upper bound above 0.03), not contaminated (G below 0.03)
    (0.7, 0.01, -0.02, 0.03, "inconclusive"),        # upper bound exactly 0.03 is not clean
    (0.7, 0.00, -0.02, 0.0299, "clean"),
    (0.97, 0.00, -0.02, 0.0, "uninformative"),       # the ceiling is inclusive
    (0.9699, 0.00, -0.02, 0.0, "clean"),
    (0.65, 0.00, -0.02, 0.0, "clean"),               # the floor is exclusive
    (0.6499, 0.00, -0.02, 0.0, "uninformative"),
    (0.7, 0.03, 0.001, 0.08, "contaminated"),        # G exactly at the bar with a positive lower bound
    (0.7, 0.05, -0.01, 0.10, "inconclusive"),        # large G but the lower bound crosses zero
    (0.7, 0.0299, 0.001, 0.08, "inconclusive"),      # lower bound above zero but G under the bar
    (0.98, 0.05, 0.02, 0.10, "uninformative"),       # uninformative outranks contaminated
])
def test_read_control_table_at_the_boundaries(best, g, lo, hi, want):
    """Every branch and boundary of the pre-registered reading, on plain numbers (no bootstrap)."""
    res = {"select_best_single": best, "primary_gap_G": {"point_estimate": g, "ci_2_5": lo, "ci_97_5": hi}}
    assert read_control(res) == want


def test_check_against_names_the_field_that_differs():
    r = gap_from_metadata(_meta(), "entities", B, SEED)
    assert check_against(r, dict(r)) == []
    held = dict(r, primary_gap_G=dict(r["primary_gap_G"], holm_p=0.001))       # Holm is applied later, across the family
    assert check_against(r, held) == []
    other = dict(r, select_best_single=0.5)
    assert any("select_best_single" in x for x in check_against(r, other))


def test_must_fail_selected_single_probe_not_confirmatory():
    m = _meta()
    m["confirmatory"]["L8"]["single_tau_0"] = False
    with pytest.raises(ValueError, match="single_tau_0 in L8 must be a confirmatory"):
        gap_from_metadata(m, "entities", B, SEED)


def test_must_fail_missing_layer_and_wrong_rule(tmp_path):
    m = _meta()
    del m["scores"]["L0"]
    with pytest.raises(ValueError, match="L0"):
        gap_from_metadata(m, "entities", B, SEED)
    import json

    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    (run / "test_metadata.json").write_text(json.dumps(_meta()))
    with pytest.raises(SystemExit, match="pre-registered rule"):
        main(["--run-id", "r", "--runs-dir", str(tmp_path / "runs"), "--rule", "structural", "--B", "50"])


def test_axbench_freeze_loads_and_differs_from_the_locked_freeze_only_where_stated():
    """The header says everything but the id, behaviors, expected sha and provenance is copied from the locked FREEZE.yaml; this makes it true."""
    from pathlib import Path

    import yaml

    from stsae.measure.run_behavior import load_and_verify_freeze_file

    root = Path(__file__).resolve().parents[1] / "configs" / "stage1"
    ax = load_and_verify_freeze_file(root / "FREEZE.axbench.yaml")
    locked = yaml.safe_load((root / "FREEZE.yaml").read_text())
    differing = {k for k in set(ax) | set(locked) if ax.get(k) != locked.get(k)}
    assert differing == {"freeze_id", "behaviors", "expected_dataset_sha256", "dataset_provenance"}
    assert ax["behaviors"] == ["axbench"] and ax["freeze_id"] == "v3_20261130"
