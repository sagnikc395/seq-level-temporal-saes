"""Comprehensive unit and gate tests for Ticket #12 (spec v2).

Source of truth: docs/prompts/15_gap_bootstrap.md
Tests gates G1 through G12 and the end-to-end integration gate.
Synthetic score data only; never touches activations or real data.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from stsae.measure.features import WINDOW_T, RecordBatch
from stsae.measure.gap import (
    VerdictConfig,
    analyze_gap,
    analyze_metadata,
    bootstrap_gap_single_behavior,
    fast_auroc,
    find_repo_root,
    format_gap_table,
    holm_step_down,
    parse_probe_name,
    resolve_run_dir,
    verdict,
)
from stsae.measure.probes import run_probe_sweep, score_test


# ============================================================================
# Helpers to generate synthetic activation batches and metadata fixtures
# ============================================================================


def make_synthetic_batch(
    seed: int = 42,
    N: int = 800,
    T: int = WINDOW_T,
    d: int = 16,
    n_clusters_per_split: int = 20,
) -> RecordBatch:
    """Generate base synthetic activation batch for probe sweep execution."""
    rng = np.random.RandomState(seed)
    H = rng.randn(N, T, d).astype(np.float32)
    t = rng.randint(80, 200, size=N)
    y = np.array([0, 1] * (N // 2), dtype=np.int64)

    n_fit = N // 2
    n_sel = N // 4
    n_test = N - n_fit - n_sel
    split = np.array(["fit"] * n_fit + ["select"] * n_sel + ["test"] * n_test, dtype=object)
    pair = np.repeat(np.arange(N // 2), 2)
    record_key = np.array([f"rec_{i:05d}" for i in range(N)], dtype=object)

    clusters = np.empty(N, dtype=object)
    for s_name, count, offset in [
        ("fit", n_fit, 0),
        ("select", n_sel, 1000),
        ("test", n_test, 2000),
    ]:
        s_idx = np.where(split == s_name)[0]
        s_pairs = np.unique(pair[s_idx])
        pairs_per_cluster = max(1, len(s_pairs) // n_clusters_per_split)
        for p in s_pairs:
            p_recs = s_idx[pair[s_idx] == p]
            clust_id = f"{s_name}_c{offset + (p // pairs_per_cluster)}"
            clusters[p_recs] = clust_id

    return RecordBatch(
        H=H,
        t=t,
        y=y,
        split=split,
        cluster=clusters,
        pair=pair,
        record_key=record_key,
    )


def make_synthetic_sweep_scores(
    y: np.ndarray,
    delta: float = 0.5,
    seed: int = 42,
    tau_star: int = 0,
) -> dict[str, list[float]]:
    """Generate synthetic test scores for all probe names used in a sweep."""
    rng = np.random.RandomState(seed)
    n = len(y)
    base = y * delta + rng.randn(n) * 0.5

    scores: dict[str, list[float]] = {
        "window_untied_K_4": (base + 0.3 * y).tolist(),
        "window_tied_K_4": (base + 0.1 * y).tolist(),
        "control_K_4": (rng.randn(n) * 0.5).tolist(),
        f"single_tau_{tau_star}": base.tolist(),
        "control_samedoc_K_4": (rng.randn(n) * 0.5).tolist(),
    }
    # Descriptive probes
    for K in (2, 6, 8):
        scores[f"window_untied_K_{K}"] = (base + 0.2 * y).tolist()
        scores[f"window_tied_K_{K}"] = (base + 0.05 * y).tolist()
        scores[f"control_K_{K}"] = (rng.randn(n) * 0.5).tolist()
        scores[f"control_samedoc_K_{K}"] = (rng.randn(n) * 0.5).tolist()
    for tau in range(4, 8):
        scores[f"single_tau_{tau}"] = (base + rng.randn(n) * 0.2).tolist()

    return scores


def make_behavior_test_metadata(
    behavior: str,
    run_id: str,
    n_clusters: int = 20,
    recs_per_cluster: int = 6,
    seed: int = 42,
    select_best_single: float = 0.75,
) -> dict[str, Any]:
    """Generate valid test_metadata.json structure for ONE behavior run (spec v2)."""
    rng = np.random.RandomState(seed)
    n = n_clusters * recs_per_cluster
    clusters = [f"clust_{c:03d}" for c in np.repeat(np.arange(n_clusters), recs_per_cluster)]
    record_keys = [f"rec_{i:04d}" for i in range(n)]
    pairs = [f"pair_{i // 2:04d}" for i in range(n)]
    y = np.tile([0, 1], n // 2).tolist()
    split = ["test"] * n

    scores: dict[str, dict[str, list[float]]] = {}
    tau_star_map: dict[str, int] = {}
    converged_map: dict[str, dict[str, bool]] = {}
    c_at_edge_map: dict[str, dict[str, bool]] = {}
    confirmatory_map: dict[str, dict[str, bool]] = {}
    probe_type_map: dict[str, dict[str, str]] = {}
    aurocs_map: dict[str, dict[str, float]] = {}
    select_aurocs_map: dict[str, dict[str, float]] = {}
    select_aurocs_by_tau_map: dict[str, dict[str, float]] = {}

    # A per-layer offset, not hash(layer): str hashing is salted per process, so
    # the synthetic scores -- and test_g9_determinism -- changed run to run.
    for layer_index, layer in enumerate(("L8", "L0")):
        t_star = 0 if layer == "L8" else 0
        tau_star_map[layer] = t_star
        delta = 0.8 if (behavior in ("entities", "structural") and layer == "L8") else 0.4
        sw_scores = make_synthetic_sweep_scores(
            np.asarray(y), delta=delta, seed=seed + 1000 * layer_index, tau_star=t_star
        )
        scores[layer] = sw_scores
        converged_map[layer] = {p: True for p in sw_scores}
        c_at_edge_map[layer] = {p: False for p in sw_scores}
        confirmatory_map[layer] = {
            p: (False if ("single_tau" in p and int(p.split("_")[-1]) > 3) else True)
            for p in sw_scores
        }
        probe_type_map[layer] = {
            p: ("single" if p.startswith("single_tau") else p.split("_")[0])
            for p in sw_scores
        }
        aurocs_map[layer] = {
            p: float(fast_auroc(np.asarray(y), np.asarray(s))) for p, s in sw_scores.items()
        }
        select_aurocs_map[layer] = {
            f"single_tau_{tau}": select_best_single - 0.02 * tau for tau in range(4)
        }
        select_aurocs_by_tau_map[layer] = {
            str(tau): select_best_single - 0.02 * tau for tau in range(4)
        }

    return {
        "run_id": run_id,
        "timestamp": "2026-11-07T12:00:00Z",
        "seed": seed,
        "record_key": record_keys,
        "cluster": clusters,
        "pair": pairs,
        "y": y,
        "split": split,
        "tau_star": tau_star_map,
        "scores": scores,
        "aurocs": aurocs_map,
        "converged": converged_map,
        "c_at_edge": c_at_edge_map,
        "confirmatory": confirmatory_map,
        "probe_type": probe_type_map,
        "select_aurocs": select_aurocs_map,
        "select_aurocs_by_tau": select_aurocs_by_tau_map,
    }


# ============================================================================
# Probe name parser tests
# ============================================================================


def test_parse_probe_name() -> None:
    """Tested probe name parser accepting exactly the 5 allowed patterns."""
    p1 = parse_probe_name("single_tau_0")
    assert p1.kind == "single" and p1.param == 0

    p2 = parse_probe_name("single_tau_5")
    assert p2.kind == "single" and p2.param == 5

    p3 = parse_probe_name("window_untied_K_4")
    assert p3.kind == "window_untied" and p3.param == 4

    p4 = parse_probe_name("window_tied_K_8")
    assert p4.kind == "window_tied" and p4.param == 8

    p5 = parse_probe_name("control_K_4")
    assert p5.kind == "control" and p5.param == 4

    p6 = parse_probe_name("control_samedoc_K_2")
    assert p6.kind == "control_samedoc" and p6.param == 2

    # Unparsable probe names must raise ValueError
    with pytest.raises(ValueError, match="Unparsable probe name"):
        parse_probe_name("window_K_4")

    with pytest.raises(ValueError, match="Unparsable probe name"):
        parse_probe_name("single_0")

    with pytest.raises(ValueError, match="Unparsable probe name"):
        parse_probe_name("arbitrary_probe")


# ============================================================================
# G1: AUROC matches sklearn on random data including ties
# ============================================================================


def test_g1_fast_auroc_matches_sklearn_including_ties() -> None:
    """G1 known answer: fast_auroc matches sklearn.metrics.roc_auc_score <= 1e-12."""
    rng = np.random.RandomState(42)

    # 1. Continuous random data without ties
    for _ in range(20):
        n = rng.randint(20, 100)
        y = rng.randint(0, 2, size=n)
        if len(np.unique(y)) < 2:
            y[0] = 1 - y[0]
        scores = rng.randn(n)

        sk_auc = float(roc_auc_score(y, scores))
        my_auc = fast_auroc(y, scores)
        assert abs(sk_auc - my_auc) <= 1e-12, f"Discrepancy: {sk_auc} vs {my_auc}"

    # 2. Discrete random data with deliberate heavy ties
    for _ in range(20):
        n = rng.randint(30, 100)
        y = rng.randint(0, 2, size=n)
        if len(np.unique(y)) < 2:
            y[0] = 1 - y[0]
        scores = rng.choice([0.1, 0.4, 0.7, 0.9], size=n)

        sk_auc = float(roc_auc_score(y, scores))
        my_auc = fast_auroc(y, scores)
        assert abs(sk_auc - my_auc) <= 1e-12, f"Discrepancy with ties: {sk_auc} vs {my_auc}"


def test_g1_must_fail_single_class() -> None:
    """G1 must-fail case: single-class label array raises ValueError."""
    y_all_zero = np.zeros(20, dtype=int)
    scores = np.random.randn(20)
    with pytest.raises(ValueError, match="at least one positive and one negative"):
        fast_auroc(y_all_zero, scores)


# ============================================================================
# G2: Holm known answers
# ============================================================================


def test_g2_holm_known_answers() -> None:
    """G2 known answer: exact matches to pre-specified test vectors."""
    assert np.allclose(holm_step_down([0.01, 0.04]), [0.02, 0.04], atol=1e-12)
    assert np.allclose(holm_step_down([0.03, 0.04]), [0.06, 0.06], atol=1e-12)
    assert np.allclose(holm_step_down([0.04, 0.01]), [0.04, 0.02], atol=1e-12)
    assert np.allclose(holm_step_down([0.7, 0.8]), [1.0, 1.0], atol=1e-12)
    assert holm_step_down([]) == []
    assert holm_step_down([0.03]) == [0.03]


def test_g2_must_fail_unadjusted_assertion() -> None:
    """G2 must-fail case: asserting raw p equals adjusted p must fail when correction applies."""
    raw = [0.01, 0.04]
    adj = holm_step_down(raw)
    with pytest.raises(AssertionError):
        assert adj[0] == raw[0]


# ============================================================================
# G3: Null false-positive rate (500 simulations, rate <= 0.075, 3 configs)
# ============================================================================


def test_g3_null_false_positive_rate() -> None:
    """G3: 500 simulated datasets under null; fraction with raw p < 0.05 is <= 0.075 across 3 configs."""
    rng = np.random.RandomState(42)
    n_datasets = 500
    B = 100

    # Config 1: single clearly above control
    rejections_c1 = 0
    for d in range(n_datasets):
        n_clusters = 20
        recs = 6
        n = n_clusters * recs
        clusters = np.repeat(np.arange(n_clusters), recs)
        y = np.tile([0, 1], n // 2)
        cluster_eff = rng.randn(n_clusters) * 0.5
        base = cluster_eff[clusters] + y * 0.6
        s_win = base + rng.randn(n) * 0.5
        s_single = base + rng.randn(n) * 0.5
        s_ctrl = rng.randn(n) * 0.5

        res = bootstrap_gap_single_behavior(
            y=y,
            clusters=clusters,
            scores_L8={"window_untied_K_4": s_win.tolist(), "window_tied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
            scores_L0={"window_untied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
            tau_star_L8=0,
            tau_star_L0=0,
            behavior="structural",
            B=B,
            seed=1000 + d,
            select_best_single=0.75,
            converged_flags={"L8": {"window_untied_K_4": True, "window_tied_K_4": True, "control_K_4": True, "single_tau_0": True}, "L0": {"window_untied_K_4": True, "control_K_4": True, "single_tau_0": True}},
            c_at_edge_flags={"L8": {"window_untied_K_4": False, "window_tied_K_4": False, "control_K_4": False, "single_tau_0": False}, "L0": {"window_untied_K_4": False, "control_K_4": False, "single_tau_0": False}},
        )
        if res["primary_gap_G"]["raw_p"] < 0.05:
            rejections_c1 += 1

    rate_c1 = rejections_c1 / n_datasets
    assert rate_c1 <= 0.075, f"Config 1 rejection rate too high: {rate_c1:.4f} > 0.075 ({rejections_c1}/{n_datasets})"

    # Config 2: single tied with control (max-inside-resample)
    rejections_c2 = 0
    for d in range(n_datasets):
        n_clusters = 20
        recs = 6
        n = n_clusters * recs
        clusters = np.repeat(np.arange(n_clusters), recs)
        y = np.tile([0, 1], n // 2)
        cluster_eff = rng.randn(n_clusters) * 0.5
        base = cluster_eff[clusters] + y * 0.6
        s_win = base + rng.randn(n) * 0.5
        s_single = base + rng.randn(n) * 0.5
        s_ctrl = base + rng.randn(n) * 0.5

        res = bootstrap_gap_single_behavior(
            y=y,
            clusters=clusters,
            scores_L8={"window_untied_K_4": s_win.tolist(), "window_tied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
            scores_L0={"window_untied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
            tau_star_L8=0,
            tau_star_L0=0,
            behavior="structural",
            B=B,
            seed=2000 + d,
            select_best_single=0.75,
            converged_flags={"L8": {"window_untied_K_4": True, "window_tied_K_4": True, "control_K_4": True, "single_tau_0": True}, "L0": {"window_untied_K_4": True, "control_K_4": True, "single_tau_0": True}},
            c_at_edge_flags={"L8": {"window_untied_K_4": False, "window_tied_K_4": False, "control_K_4": False, "single_tau_0": False}, "L0": {"window_untied_K_4": False, "control_K_4": False, "single_tau_0": False}},
        )
        if res["primary_gap_G"]["raw_p"] < 0.05:
            rejections_c2 += 1

    rate_c2 = rejections_c2 / n_datasets
    assert rate_c2 <= 0.075, f"Config 2 rejection rate too high: {rate_c2:.4f} > 0.075 ({rejections_c2}/{n_datasets})"

    # Config 3: entities path with nonzero D_L0
    rejections_c3 = 0
    for d in range(n_datasets):
        n_clusters = 20
        recs = 6
        n = n_clusters * recs
        clusters = np.repeat(np.arange(n_clusters), recs)
        y = np.tile([0, 1], n // 2)
        cluster_eff = rng.randn(n_clusters) * 0.5
        base = cluster_eff[clusters] + y * 0.6
        s_win_L8 = base + y * 0.2 + rng.randn(n) * 0.5
        s_single_L8 = base + rng.randn(n) * 0.5
        s_ctrl_L8 = rng.randn(n) * 0.5

        s_win_L0 = base + y * 0.2 + rng.randn(n) * 0.5
        s_single_L0 = base + rng.randn(n) * 0.5
        s_ctrl_L0 = rng.randn(n) * 0.5

        res = bootstrap_gap_single_behavior(
            y=y,
            clusters=clusters,
            scores_L8={"window_untied_K_4": s_win_L8.tolist(), "window_tied_K_4": s_win_L8.tolist(), "single_tau_0": s_single_L8.tolist(), "control_K_4": s_ctrl_L8.tolist()},
            scores_L0={"window_untied_K_4": s_win_L0.tolist(), "single_tau_0": s_single_L0.tolist(), "control_K_4": s_ctrl_L0.tolist()},
            tau_star_L8=0,
            tau_star_L0=0,
            behavior="entities",
            B=B,
            seed=3000 + d,
            select_best_single=0.75,
            converged_flags={"L8": {"window_untied_K_4": True, "window_tied_K_4": True, "control_K_4": True, "single_tau_0": True}, "L0": {"window_untied_K_4": True, "control_K_4": True, "single_tau_0": True}},
            c_at_edge_flags={"L8": {"window_untied_K_4": False, "window_tied_K_4": False, "control_K_4": False, "single_tau_0": False}, "L0": {"window_untied_K_4": False, "control_K_4": False, "single_tau_0": False}},
        )
        if res["primary_gap_G"]["raw_p"] < 0.05:
            rejections_c3 += 1

    rate_c3 = rejections_c3 / n_datasets
    assert rate_c3 <= 0.075, f"Config 3 rejection rate too high: {rate_c3:.4f} > 0.075 ({rejections_c3}/{n_datasets})"


def test_g3_must_fail_record_level_bootstrap() -> None:
    """G3 must-fail: swapping in record-level bootstrap pushes rejection rate above 0.075 across 500 datasets."""
    rng = np.random.RandomState(42)
    n_datasets = 500
    B = 100
    rejections_naive = 0

    for d in range(n_datasets):
        n_clusters = 20
        recs = 8
        n = n_clusters * recs
        clusters = np.repeat(np.arange(n_clusters), recs)
        cluster_p = rng.beta(2, 2, size=n_clusters)
        y = np.zeros(n, dtype=int)
        for c in range(n_clusters):
            idx = np.where(clusters == c)[0]
            y[idx] = (rng.rand(len(idx)) < cluster_p[c]).astype(int)
        if len(np.unique(y)) < 2:
            y[0] = 1 - y[0]

        u_win = rng.randn(n_clusters) * 0.8
        u_single = rng.randn(n_clusters) * 0.8
        s_win = y * (0.5 + u_win[clusters]) + rng.randn(n) * 0.4
        s_single = y * (0.5 + u_single[clusters]) + rng.randn(n) * 0.4
        s_ctrl = rng.randn(n) * 0.4

        res = bootstrap_gap_single_behavior(
            y=y,
            clusters=np.arange(n),  # Naive record bootstrap
            scores_L8={"window_untied_K_4": s_win.tolist(), "window_tied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
            scores_L0={"window_untied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
            tau_star_L8=0,
            tau_star_L0=0,
            behavior="structural",
            B=B,
            seed=4000 + d,
            select_best_single=0.75,
            converged_flags={"L8": {"window_untied_K_4": True, "window_tied_K_4": True, "control_K_4": True, "single_tau_0": True}, "L0": {"window_untied_K_4": True, "control_K_4": True, "single_tau_0": True}},
            c_at_edge_flags={"L8": {"window_untied_K_4": False, "window_tied_K_4": False, "control_K_4": False, "single_tau_0": False}, "L0": {"window_untied_K_4": False, "control_K_4": False, "single_tau_0": False}},
        )
        if res["primary_gap_G"]["raw_p"] < 0.05:
            rejections_naive += 1

    rate_naive = rejections_naive / n_datasets
    assert rate_naive > 0.075, f"Naive bootstrap did not inflate false positive rate: {rate_naive:.4f}"


# ============================================================================
# G4: Known effect
# ============================================================================


def test_g4_known_effect() -> None:
    """G4 known answer: window AUROC 0.08 above single, 40 clusters x 10 records:

    G within 0.02 of 0.08, CI excludes 0, passes.
    """
    rng = np.random.RandomState(42)
    n_clusters = 40
    recs_per_cluster = 10
    n = n_clusters * recs_per_cluster
    clusters = np.repeat(np.arange(n_clusters), recs_per_cluster)
    y = np.tile([0, 1], n // 2)

    delta_s = 0.73
    delta_w = 1.13
    s_single = y * delta_s + rng.randn(n)
    s_win = y * delta_w + rng.randn(n)
    s_ctrl = rng.randn(n)

    auc_s = fast_auroc(y, s_single)
    auc_w = fast_auroc(y, s_win)
    diff = auc_w - auc_s
    assert abs(diff - 0.08) <= 0.02

    res = bootstrap_gap_single_behavior(
        y=y,
        clusters=clusters,
        scores_L8={
            "window_untied_K_4": s_win.tolist(),
            "window_tied_K_4": s_single.tolist(),
            "single_tau_0": s_single.tolist(),
            "control_K_4": s_ctrl.tolist(),
        },
        scores_L0={
            "window_untied_K_4": s_win.tolist(),
            "single_tau_0": s_single.tolist(),
            "control_K_4": s_ctrl.tolist(),
        },
        tau_star_L8=0,
        tau_star_L0=0,
        behavior="structural",
        B=1000,
        seed=42,
        select_best_single=0.75,
        converged_flags={"L8": {"window_untied_K_4": True, "window_tied_K_4": True, "control_K_4": True, "single_tau_0": True}, "L0": {"window_untied_K_4": True, "control_K_4": True, "single_tau_0": True}},
        c_at_edge_flags={"L8": {"window_untied_K_4": False, "window_tied_K_4": False, "control_K_4": False, "single_tau_0": False}, "L0": {"window_untied_K_4": False, "control_K_4": False, "single_tau_0": False}},
    )

    g = res["primary_gap_G"]["point_estimate"]
    ci_l = res["primary_gap_G"]["ci_2_5"]
    raw_p = res["primary_gap_G"]["raw_p"]

    assert abs(g - 0.08) <= 0.02
    assert ci_l > 0.0

    res["primary_gap_G"]["holm_p"] = raw_p
    res["secondary_gap_S"]["holm_p"] = res["secondary_gap_S"]["raw_p"]
    verd = verdict({"structural": res})
    assert res["primary_gap_G"]["passed"] is True
    assert verd["h1_status"] == "supported"


# ============================================================================
# G5: Clustering matters
# ============================================================================


def test_g5_clustering_matters() -> None:
    """G5 known answer: strong intra-cluster correlation yields ci_width_cluster > ci_width_naive."""
    rng = np.random.RandomState(42)
    n_clusters = 40
    recs_per_cluster = 10
    n = n_clusters * recs_per_cluster
    clusters = np.repeat(np.arange(n_clusters), recs_per_cluster)

    cluster_p = rng.beta(2, 2, size=n_clusters)
    y = np.zeros(n, dtype=int)
    for c in range(n_clusters):
        idx = np.where(clusters == c)[0]
        y[idx] = (rng.rand(len(idx)) < cluster_p[c]).astype(int)

    cluster_eff_win = rng.randn(n_clusters) * 0.8
    cluster_eff_single = rng.randn(n_clusters) * 0.2

    s_win = y * (1.0 + cluster_eff_win[clusters]) + rng.randn(n) * 0.5
    s_single = y * (0.5 + cluster_eff_single[clusters]) + rng.randn(n) * 0.5
    s_ctrl = rng.randn(n) * 0.5

    conv_f = {"L8": {"window_untied_K_4": True, "window_tied_K_4": True, "control_K_4": True, "single_tau_0": True}, "L0": {"window_untied_K_4": True, "control_K_4": True, "single_tau_0": True}}
    edge_f = {"L8": {"window_untied_K_4": False, "window_tied_K_4": False, "control_K_4": False, "single_tau_0": False}, "L0": {"window_untied_K_4": False, "control_K_4": False, "single_tau_0": False}}

    res_cluster = bootstrap_gap_single_behavior(
        y=y,
        clusters=clusters,
        scores_L8={"window_untied_K_4": s_win.tolist(), "window_tied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
        scores_L0={"window_untied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
        tau_star_L8=0,
        tau_star_L0=0,
        behavior="structural",
        B=2000,
        seed=42,
        select_best_single=0.75,
        converged_flags=conv_f,
        c_at_edge_flags=edge_f,
    )
    ci_w_cluster = res_cluster["primary_gap_G"]["ci_97_5"] - res_cluster["primary_gap_G"]["ci_2_5"]

    res_naive = bootstrap_gap_single_behavior(
        y=y,
        clusters=np.arange(n),
        scores_L8={"window_untied_K_4": s_win.tolist(), "window_tied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
        scores_L0={"window_untied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
        tau_star_L8=0,
        tau_star_L0=0,
        behavior="structural",
        B=2000,
        seed=42,
        select_best_single=0.75,
        converged_flags=conv_f,
        c_at_edge_flags=edge_f,
    )
    ci_w_naive = res_naive["primary_gap_G"]["ci_97_5"] - res_naive["primary_gap_G"]["ci_2_5"]

    assert ci_w_cluster > ci_w_naive


# ============================================================================
# G6: Pairing & D_L0 := 0 path & recorded draw log
# ============================================================================


def test_g6_pairing_and_d_l0_zero_path() -> None:
    """G6 known answer: L8 and L0 share identical cluster draws;

    assert on recorded draw log; structural G == D_L8; entities G == D_L8 - D_L0.
    """
    meta_str = make_behavior_test_metadata("structural", "run_str", n_clusters=20, recs_per_cluster=6, seed=42)
    meta_ent = make_behavior_test_metadata("entities", "run_ent", n_clusters=20, recs_per_cluster=6, seed=43)

    res = analyze_metadata({"structural": meta_str, "entities": meta_ent}, B=500, seed=42, return_draws=True)

    # Assert recorded draw logs exist and have correct shape
    assert "draw_logs" in res
    assert "structural" in res["draw_logs"]
    assert "entities" in res["draw_logs"]
    draws_str = res["draw_logs"]["structural"]
    assert len(draws_str) == 500
    assert len(draws_str[0]) == 20
    draws_ent = res["draw_logs"]["entities"]
    assert len(draws_ent) == 500
    assert len(draws_ent[0]) == 20

    struct = res["behaviors"]["structural"]
    assert np.isclose(struct["primary_gap_G"]["point_estimate"], struct["D_L8"]["point_estimate"], atol=1e-12)

    ent = res["behaviors"]["entities"]
    expected_g_ent = ent["D_L8"]["point_estimate"] - ent["D_L0"]["point_estimate"]
    assert np.isclose(ent["primary_gap_G"]["point_estimate"], expected_g_ent, atol=1e-12)

    # Rebuild G for each replicate from the recorded draw log, using ONE index set for both L8 and L0
    y_ent = np.asarray(meta_ent["y"], dtype=np.int64)
    clust_ent = np.asarray(meta_ent["cluster"], dtype=object)
    uclust_ent = np.unique(clust_ent)
    uclust_ent.sort()
    cluster_indices_ent = {c: np.where(clust_ent == c)[0] for c in uclust_ent}

    s_L8_win = np.asarray(meta_ent["scores"]["L8"]["window_untied_K_4"], dtype=np.float64)
    s_L8_single = np.asarray(meta_ent["scores"]["L8"]["single_tau_0"], dtype=np.float64)
    s_L8_ctrl = np.asarray(meta_ent["scores"]["L8"]["control_K_4"], dtype=np.float64)

    s_L0_win = np.asarray(meta_ent["scores"]["L0"]["window_untied_K_4"], dtype=np.float64)
    s_L0_single = np.asarray(meta_ent["scores"]["L0"]["single_tau_0"], dtype=np.float64)
    s_L0_ctrl = np.asarray(meta_ent["scores"]["L0"]["control_K_4"], dtype=np.float64)

    rebuilt_G_ent: list[float] = []
    for draw in draws_ent:
        idx = np.concatenate([cluster_indices_ent[c] for c in draw])
        y_b = y_ent[idx]
        pos_b = np.sum(y_b == 1)
        if pos_b == 0 or pos_b == len(y_b):
            continue
        auc_L8_win_b = fast_auroc(y_b, s_L8_win[idx])
        auc_L8_single_b = fast_auroc(y_b, s_L8_single[idx])
        auc_L8_ctrl_b = fast_auroc(y_b, s_L8_ctrl[idx])
        d_L8_b = auc_L8_win_b - max(auc_L8_single_b, auc_L8_ctrl_b)

        auc_L0_win_b = fast_auroc(y_b, s_L0_win[idx])
        auc_L0_single_b = fast_auroc(y_b, s_L0_single[idx])
        auc_L0_ctrl_b = fast_auroc(y_b, s_L0_ctrl[idx])
        d_L0_b = auc_L0_win_b - max(auc_L0_single_b, auc_L0_ctrl_b)

        rebuilt_G_ent.append(d_L8_b - d_L0_b)

    rebuilt_ci_2_5 = float(np.percentile(rebuilt_G_ent, 2.5))
    rebuilt_ci_97_5 = float(np.percentile(rebuilt_G_ent, 97.5))

    ent_G = ent["primary_gap_G"]
    assert np.isclose(rebuilt_ci_2_5, ent_G["ci_2_5"], atol=1e-12)
    assert np.isclose(rebuilt_ci_97_5, ent_G["ci_97_5"], atol=1e-12)


# ============================================================================
# G7: Max inside resample
# ============================================================================


def test_g7_max_inside_resample() -> None:
    """G7 known answer: calls gap.py bootstrap on case where control beats single in some resamples

    and asserts the result differs from a fixed-argmax computation; fixed argmax assertion fails.
    """
    rng = np.random.RandomState(42)
    n_clusters = 30
    recs_per_cluster = 6
    n = n_clusters * recs_per_cluster
    clusters = np.repeat(np.arange(n_clusters), recs_per_cluster)
    y = np.tile([0, 1], n // 2)

    s_win = y * 1.0 + rng.randn(n) * 0.5
    s_single = y * 0.6 + rng.randn(n) * 0.5
    s_ctrl = y * 0.6 + rng.randn(n) * 0.5

    conv_f = {"L8": {"window_untied_K_4": True, "window_tied_K_4": True, "control_K_4": True, "single_tau_0": True}, "L0": {"window_untied_K_4": True, "control_K_4": True, "single_tau_0": True}}
    edge_f = {"L8": {"window_untied_K_4": False, "window_tied_K_4": False, "control_K_4": False, "single_tau_0": False}, "L0": {"window_untied_K_4": False, "control_K_4": False, "single_tau_0": False}}

    res = bootstrap_gap_single_behavior(
        y=y,
        clusters=clusters,
        scores_L8={"window_untied_K_4": s_win.tolist(), "window_tied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
        scores_L0={"window_untied_K_4": s_win.tolist(), "single_tau_0": s_single.tolist(), "control_K_4": s_ctrl.tolist()},
        tau_star_L8=0,
        tau_star_L0=0,
        behavior="structural",
        B=2000,
        seed=42,
        select_best_single=0.75,
        converged_flags=conv_f,
        c_at_edge_flags=edge_f,
    )

    cluster_indices = {c: np.where(clusters == c)[0] for c in np.unique(clusters)}
    draw_rng = np.random.RandomState(42)
    d_inside = []
    d_fixed = []
    auc_s_pt = fast_auroc(y, s_single)
    auc_c_pt = fast_auroc(y, s_ctrl)
    fixed_is_single = auc_s_pt >= auc_c_pt

    for _ in range(2000):
        draw = draw_rng.choice(np.unique(clusters), size=len(np.unique(clusters)), replace=True)
        idx = np.concatenate([cluster_indices[c] for c in draw])
        y_b = y[idx]
        if np.sum(y_b == 1) in (0, len(y_b)):
            continue
        aw = fast_auroc(y_b, s_win[idx])
        as_ = fast_auroc(y_b, s_single[idx])
        ac = fast_auroc(y_b, s_ctrl[idx])
        d_inside.append(aw - max(as_, ac))
        d_fixed.append(aw - (as_ if fixed_is_single else ac))

    mean_d_inside = np.mean(d_inside)
    mean_d_fixed = np.mean(d_fixed)
    assert mean_d_fixed - mean_d_inside > 0.005

    # Assert res["primary_gap_G"]["bias"] + res["primary_gap_G"]["point_estimate"]
    # is approximately mean_d_inside (the test's own mean of D computed with the max INSIDE each replicate, atol 1e-12)
    # and is NOT approximately mean_d_fixed (max fixed from the point estimates).
    reported_mean_d = res["primary_gap_G"]["bias"] + res["primary_gap_G"]["point_estimate"]
    assert np.isclose(reported_mean_d, mean_d_inside, atol=1e-12)
    assert not np.isclose(reported_mean_d, mean_d_fixed, atol=1e-3)
    assert mean_d_fixed - reported_mean_d > 0.005

    # Must-fail: asserting equality to fixed argmax must fail
    with pytest.raises(AssertionError):
        assert np.isclose(reported_mean_d, mean_d_fixed, atol=1e-3)


# ============================================================================
# G8: Verdict table-driven & MUST-FAIL cases
# ============================================================================


def make_dummy_behavior_result(
    g_pt: float,
    g_ci_u: float,
    g_holm_p: float,
    s_pt: float,
    s_holm_p: float,
    d8_pt: float = 0.05,
    ceiling: bool = False,
    floor: bool = False,
    select_best_single: float = 0.75,
) -> dict[str, Any]:
    """Helper to build behavior dictionary for verdict unit testing."""
    return {
        "select_best_single": select_best_single,
        "primary_gap_G": {
            "point_estimate": g_pt,
            "ci_2_5": g_pt - 0.05,
            "ci_97_5": g_ci_u,
            "ci_lower_95": g_pt - 0.04,
            "raw_p": g_holm_p,
            "holm_p": g_holm_p,
            "passed": False,
        },
        "secondary_gap_S": {
            "point_estimate": s_pt,
            "ci_2_5": s_pt - 0.05,
            "ci_97_5": s_pt + 0.05,
            "ci_lower_95": s_pt - 0.04,
            "raw_p": s_holm_p,
            "holm_p": s_holm_p,
            "passed": False,
        },
        "D_L8": {
            "point_estimate": d8_pt,
            "ci_2_5": d8_pt - 0.05,
            "ci_97_5": d8_pt + 0.05,
        },
        "flags": {
            "bias_G": False,
            "bias_S": False,
            "skip_rate": False,
            "unconverged": False,
            "c_at_edge": False,
            "ceiling": ceiling,
            "floor": floor,
        },
    }


def test_g8_verdict_table_driven() -> None:
    """G8 known answers: supported-broad/single, not supported, inconclusive, floor, ceiling, order claims."""
    cfg = VerdictConfig()

    # Case 1: supported-broad
    res_broad = {
        "structural": make_dummy_behavior_result(g_pt=0.05, g_ci_u=0.08, g_holm_p=0.01, s_pt=0.04, s_holm_p=0.02),
        "entities": make_dummy_behavior_result(g_pt=0.04, g_ci_u=0.07, g_holm_p=0.02, s_pt=0.03, s_holm_p=0.03, d8_pt=0.05),
    }
    v_broad = verdict(res_broad, cfg=cfg)
    assert v_broad["h1_status"] == "supported" and v_broad["h1_label"] == "broad"
    assert "Order-dependent gain supported" in v_broad["text"]

    # Case 2: supported-single
    res_single = {
        "structural": make_dummy_behavior_result(g_pt=0.05, g_ci_u=0.08, g_holm_p=0.01, s_pt=0.04, s_holm_p=0.02),
        "entities": make_dummy_behavior_result(g_pt=0.01, g_ci_u=0.05, g_holm_p=0.20, s_pt=0.01, s_holm_p=0.30, d8_pt=0.01),
    }
    v_single = verdict(res_single, cfg=cfg)
    assert v_single["h1_status"] == "supported" and v_single["h1_label"] == "single"

    # Case 3: not supported (neither passes, both upper CI < 0.03, neither excluded)
    res_not_supp = {
        "structural": make_dummy_behavior_result(g_pt=0.01, g_ci_u=0.025, g_holm_p=0.30, s_pt=0.01, s_holm_p=0.30),
        "entities": make_dummy_behavior_result(g_pt=0.00, g_ci_u=0.020, g_holm_p=0.40, s_pt=0.00, s_holm_p=0.40),
    }
    v_not_supp = verdict(res_not_supp, cfg=cfg)
    assert v_not_supp["h1_status"] == "not supported"

    # Case 4: inconclusive (neither passes, upper CI >= 0.03)
    res_inconcl = {
        "structural": make_dummy_behavior_result(g_pt=0.02, g_ci_u=0.05, g_holm_p=0.15, s_pt=0.01, s_holm_p=0.30),
        "entities": make_dummy_behavior_result(g_pt=0.01, g_ci_u=0.02, g_holm_p=0.40, s_pt=0.00, s_holm_p=0.40),
    }
    v_inconcl = verdict(res_inconcl, cfg=cfg)
    assert v_inconcl["h1_status"] == "inconclusive"

    # Case 5: Floor case on structural
    res_floor = {
        "structural": make_dummy_behavior_result(g_pt=0.05, g_ci_u=0.08, g_holm_p=0.01, s_pt=0.04, s_holm_p=0.02, floor=True, select_best_single=0.62),
        "entities": make_dummy_behavior_result(g_pt=0.04, g_ci_u=0.07, g_holm_p=0.02, s_pt=0.03, s_holm_p=0.03),
    }
    v_floor = verdict(res_floor, cfg=cfg)
    assert res_floor["structural"]["primary_gap_G"]["passed"] is False
    assert "uninformative, excluded; a null is not evidence against H1" in v_floor["text"]

    # Case 6: Ceiling case on entities
    res_ceil = {
        "structural": make_dummy_behavior_result(g_pt=0.05, g_ci_u=0.08, g_holm_p=0.01, s_pt=0.04, s_holm_p=0.02),
        "entities": make_dummy_behavior_result(g_pt=0.04, g_ci_u=0.07, g_holm_p=0.02, s_pt=0.03, s_holm_p=0.03, ceiling=True, select_best_single=0.98),
    }
    v_ceil = verdict(res_ceil, cfg=cfg)
    assert res_ceil["entities"]["primary_gap_G"]["passed"] is False
    assert "at ceiling, excluded; a null is not evidence against H1" in v_ceil["text"]

    # Case 7: Excluded confirmatory behavior must NEVER produce "not supported"
    res_excluded_no_not_supp = {
        "structural": make_dummy_behavior_result(g_pt=0.01, g_ci_u=0.025, g_holm_p=0.30, s_pt=0.01, s_holm_p=0.30),
        "entities": make_dummy_behavior_result(g_pt=0.00, g_ci_u=0.020, g_holm_p=0.40, s_pt=0.00, s_holm_p=0.40, floor=True, select_best_single=0.60),
    }
    v_excl = verdict(res_excluded_no_not_supp, cfg=cfg)
    assert v_excl["h1_status"] == "inconclusive", "Excluded behavior must block 'not supported'"

    # Case 8: Order claim blocked when S fails (G passed, S failed)
    res_order_blocked = {
        "structural": make_dummy_behavior_result(g_pt=0.05, g_ci_u=0.08, g_holm_p=0.01, s_pt=0.01, s_holm_p=0.20),
        "entities": make_dummy_behavior_result(g_pt=0.01, g_ci_u=0.05, g_holm_p=0.20, s_pt=0.01, s_holm_p=0.30),
    }
    v_order_blocked = verdict(res_order_blocked, cfg=cfg)
    assert "The gain cannot be attributed to order" in v_order_blocked["text"]

    # Case 9: Order claim NOT printed when G failed
    res_g_failed = {
        "structural": make_dummy_behavior_result(g_pt=0.01, g_ci_u=0.025, g_holm_p=0.30, s_pt=0.04, s_holm_p=0.01),
        "entities": make_dummy_behavior_result(g_pt=0.01, g_ci_u=0.025, g_holm_p=0.30, s_pt=0.04, s_holm_p=0.01),
    }
    v_g_failed = verdict(res_g_failed, cfg=cfg)
    assert "attributed to order" not in v_g_failed["text"]
    assert "Order-dependent" not in v_g_failed["text"]


def test_g8_family_of_one_refusal() -> None:
    """G8: Refuse to run unless BOTH structural and entities are present."""
    meta_str = make_behavior_test_metadata("structural", "run_str")
    with pytest.raises(ValueError, match="Both 'structural' and 'entities' must be present"):
        analyze_metadata({"structural": meta_str})


def test_g8_must_fail_verdict_thresholds() -> None:
    """G8 MUST-FAIL: G=0.02 with p<0.05 does not pass; G=0.04 with p>0.05 does not pass; entities D_L8 < 0.03 fails."""
    res1 = {"structural": make_dummy_behavior_result(g_pt=0.02, g_ci_u=0.05, g_holm_p=0.01, s_pt=0.04, s_holm_p=0.02)}
    verdict(res1)
    assert res1["structural"]["primary_gap_G"]["passed"] is False

    res2 = {"structural": make_dummy_behavior_result(g_pt=0.04, g_ci_u=0.08, g_holm_p=0.10, s_pt=0.04, s_holm_p=0.02)}
    verdict(res2)
    assert res2["structural"]["primary_gap_G"]["passed"] is False

    res3 = {"entities": make_dummy_behavior_result(g_pt=0.05, g_ci_u=0.08, g_holm_p=0.01, s_pt=0.04, s_holm_p=0.02, d8_pt=0.01)}
    verdict(res3)
    assert res3["entities"]["primary_gap_G"]["passed"] is False


# ============================================================================
# G9: Determinism
# ============================================================================


def test_g9_determinism() -> None:
    """G9 known answer: same seed yields identical results; different seed changes draws."""
    meta_str = make_behavior_test_metadata("structural", "run_str", n_clusters=20, recs_per_cluster=6, seed=42)
    meta_ent = make_behavior_test_metadata("entities", "run_ent", n_clusters=20, recs_per_cluster=6, seed=43)

    res1 = analyze_metadata({"structural": meta_str, "entities": meta_ent}, B=500, seed=42)
    res2 = analyze_metadata({"structural": meta_str, "entities": meta_ent}, B=500, seed=42)

    res1_clean = dict(res1)
    res2_clean = dict(res2)
    res1_clean.pop("timestamp", None)
    res2_clean.pop("timestamp", None)
    assert json.dumps(res1_clean, sort_keys=True) == json.dumps(res2_clean, sort_keys=True)
    assert res1["table"] == res2["table"]

    res3 = analyze_metadata({"structural": meta_str, "entities": meta_ent}, B=500, seed=99)
    assert not np.isclose(
        res1["behaviors"]["structural"]["primary_gap_G"]["ci_2_5"],
        res3["behaviors"]["structural"]["primary_gap_G"]["ci_2_5"],
        atol=1e-8,
    )


# ============================================================================
# G10: Refusals
# ============================================================================


def test_g10_refusals(tmp_path: Path) -> None:
    """G10 known answer: invalid paths, ledgers, and schemas are refused."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)

    # 1. Missing or in-progress ledger raises RuntimeError
    run_dir = runs_dir / "in_progress_run"
    run_dir.mkdir(parents=True)
    with open(run_dir / "TEST_READ", "w", encoding="utf-8") as f:
        f.write("TEST_READ timestamp=2026-11-07T12:00:00Z status=in_progress\n")

    meta = make_behavior_test_metadata("structural", "in_progress_run", n_clusters=20, recs_per_cluster=6, seed=42)
    with open(run_dir / "test_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    with pytest.raises(RuntimeError, match="TEST_READ completed"):
        analyze_gap({"structural": "in_progress_run", "entities": "in_progress_run"}, out_run_id="gap_out", runs_dir=runs_dir)

    # 2. Record key mismatch between L8 and L0 raises ValueError
    meta_mismatch = make_behavior_test_metadata("structural", "mismatch_run", n_clusters=20, recs_per_cluster=6, seed=42)
    meta_ent = make_behavior_test_metadata("entities", "run_ent", n_clusters=20, recs_per_cluster=6, seed=43)
    n = len(meta_mismatch["record_key"])
    meta_mismatch["record_key"] = {
        "L8": [f"k_{i}" for i in range(n)],
        "L0": [f"k_{n - i - 1}" for i in range(n)],
    }
    with pytest.raises(ValueError, match="record_key mismatch"):
        analyze_metadata({"structural": meta_mismatch, "entities": meta_ent}, B=200, seed=42)

    # 3. Missing tau_star raises ValueError
    meta_no_tau = make_behavior_test_metadata("structural", "no_tau_run")
    del meta_no_tau["tau_star"]["L8"]
    with pytest.raises(ValueError, match="tau_star missing"):
        analyze_metadata({"structural": meta_no_tau, "entities": meta_ent}, B=200, seed=42)

    # 4. Non-confirmatory single at tau* raises ValueError
    meta_bad_conf = make_behavior_test_metadata("structural", "bad_conf_run")
    meta_bad_conf["confirmatory"]["L8"]["single_tau_0"] = False
    with pytest.raises(ValueError, match="must be True"):
        analyze_metadata({"structural": meta_bad_conf, "entities": meta_ent}, B=200, seed=42)

    # 5. Missing converged or c_at_edge raises ValueError
    meta_no_conv = make_behavior_test_metadata("structural", "no_conv_run")
    del meta_no_conv["converged"]
    with pytest.raises(ValueError, match="Missing 'converged'"):
        analyze_metadata({"structural": meta_no_conv, "entities": meta_ent}, B=200, seed=42)

    # 6. Missing select_aurocs raises ValueError
    meta_no_sel = make_behavior_test_metadata("structural", "no_sel_run")
    del meta_no_sel["select_aurocs"]
    del meta_no_sel["select_aurocs_by_tau"]
    with pytest.raises(ValueError, match="Missing select_aurocs"):
        analyze_metadata({"structural": meta_no_sel, "entities": meta_ent}, B=200, seed=42)


# ============================================================================
# G11: Exclusions (planted non-confirmatory single and control_samedoc ignored)
# ============================================================================


def test_g11_exclusions_planted_probes_ignored() -> None:
    """G11: planted non-confirmatory single at tau 5 and planted control_samedoc must be ignored."""
    n = 60
    clusters = np.repeat(np.arange(10), 6)
    y = np.tile([0, 1], n // 2)

    # Local seeded RNG (the global one made this gate depend on test order) and
    # enough noise that no AUROC saturates at 1.0 (a saturated window gives D == 0).
    rng_g11 = np.random.RandomState(11)
    s_win = y * 1.6 + rng_g11.randn(n) * 0.8
    s_single0 = y * 0.6 + rng_g11.randn(n) * 0.8
    s_ctrl = y * 0.4 + rng_g11.randn(n) * 0.8

    # Planted probes with superior AUROCs (> 0.95)
    s_single5_planted = y * 2.0
    s_samedoc_planted = y * 2.0

    scores_L8 = {
        "window_untied_K_4": s_win.tolist(),
        "window_tied_K_4": s_win.tolist(),
        "single_tau_0": s_single0.tolist(),
        "control_K_4": s_ctrl.tolist(),
        "single_tau_5": s_single5_planted.tolist(),
        "control_samedoc_K_4": s_samedoc_planted.tolist(),
    }
    scores_L0 = {
        "window_untied_K_4": s_win.tolist(),
        "single_tau_0": s_single0.tolist(),
        "control_K_4": s_ctrl.tolist(),
    }

    conv_f = {
        "L8": {"window_untied_K_4": True, "window_tied_K_4": True, "control_K_4": True, "single_tau_0": True, "single_tau_5": True, "control_samedoc_K_4": True},
        "L0": {"window_untied_K_4": True, "control_K_4": True, "single_tau_0": True},
    }
    edge_f = {
        "L8": {"window_untied_K_4": False, "window_tied_K_4": False, "control_K_4": False, "single_tau_0": False, "single_tau_5": False, "control_samedoc_K_4": False},
        "L0": {"window_untied_K_4": False, "control_K_4": False, "single_tau_0": False},
    }
    conf_f = {
        "L8": {"single_tau_0": True, "single_tau_5": False},
        "L0": {"single_tau_0": True},
    }
    ptype_f = {
        "L8": {"single_tau_0": "single", "single_tau_5": "single_descriptive"},
        "L0": {"single_tau_0": "single"},
    }

    res = bootstrap_gap_single_behavior(
        y=y,
        clusters=clusters,
        scores_L8=scores_L8,
        scores_L0=scores_L0,
        tau_star_L8=0,  # tau* is 0; single_tau_5 must NOT be used
        tau_star_L0=0,
        behavior="structural",
        B=500,
        seed=42,
        confirmatory_flags=conf_f,
        probe_types=ptype_f,
        select_best_single=0.75,
        converged_flags=conv_f,
        c_at_edge_flags=edge_f,
    )

    d_l8 = res["D_L8"]["point_estimate"]
    auc_win = fast_auroc(y, s_win)
    auc_s0 = fast_auroc(y, s_single0)
    auc_ctrl = fast_auroc(y, s_ctrl)
    expected_d_l8 = auc_win - max(auc_s0, auc_ctrl)

    assert np.isclose(d_l8, expected_d_l8, atol=1e-12)
    assert d_l8 > 0.0


# ============================================================================
# G12: Isolation AST scan
# ============================================================================


def test_g12_isolation_ast_scan() -> None:
    """G12 known answer: AST-scan src/stsae/measure/gap.py ensures zero forbidden names/imports."""
    gap_py_path = find_repo_root() / "src" / "stsae" / "measure" / "gap.py"
    assert gap_py_path.exists(), f"gap.py not found at {gap_py_path}"

    with open(gap_py_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=str(gap_py_path))

    forbidden = {
        "score_test",
        "predict_proba",
        "score_auroc",
        "get_split_indices",
        "roc_auc_score",
        "sklearn",
        "probes",
        "features",
    }

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if alias.name in forbidden or any(p in forbidden for p in parts):
                    violations.append(f"Line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            parts = mod.split(".")
            if mod in forbidden or any(p in forbidden for p in parts):
                violations.append(f"Line {node.lineno}: from {mod} import ...")
            for alias in node.names:
                if alias.name in forbidden:
                    violations.append(f"Line {node.lineno}: from {mod} import {alias.name}")
        elif isinstance(node, ast.Name):
            if node.id in forbidden:
                violations.append(f"Line {node.lineno}: Name identifier '{node.id}'")
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden:
                violations.append(f"Line {node.lineno}: Attribute access '{node.attr}'")

    assert not violations, "Forbidden isolation names found in gap.py:\n" + "\n".join(violations)


# ============================================================================
# NEW Integration Gate: End-to-end execution on REAL files from score_test
# ============================================================================


def test_integration_end_to_end_on_real_saved_files(tmp_path: Path) -> None:
    """Integration gate: use a DIFFERENT batch for L0 than L8 (detectable swap),

    assert (a) select_best_single read from file, (b) entities D_L0 path (G != D_L8 for entities,
    G == D_L8 for structural), and (c) flag reads.
    """
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)

    # Entities batches: L0 has different H than L8 (same metadata)
    batch_ent_L8 = make_synthetic_batch(seed=42, N=300, d=16)
    batch_ent_L0 = make_synthetic_batch(seed=42, N=300, d=16)
    rng_l0 = np.random.RandomState(999)
    batch_ent_L0.H = rng_l0.randn(*batch_ent_L0.H.shape).astype(np.float32)

    # Structural batches: L0 has different H than L8 (same metadata)
    batch_str_L8 = make_synthetic_batch(seed=43, N=300, d=16)
    batch_str_L0 = make_synthetic_batch(seed=43, N=300, d=16)
    rng_str_l0 = np.random.RandomState(888)
    batch_str_L0.H = rng_str_l0.randn(*batch_str_L0.H.shape).astype(np.float32)

    sw_ent_L8 = run_probe_sweep(batch_ent_L8, seed=42, tau_max=3, k_values=(4,))
    sw_ent_L0 = run_probe_sweep(batch_ent_L0, seed=42, tau_max=3, k_values=(4,))
    sw_str_L8 = run_probe_sweep(batch_str_L8, seed=43, tau_max=3, k_values=(4,))
    sw_str_L0 = run_probe_sweep(batch_str_L0, seed=43, tau_max=3, k_values=(4,))

    # Real score_test execution producing ledger and test_metadata.json
    score_test("run_entities", sweeps={"L8": sw_ent_L8, "L0": sw_ent_L0}, _test_only_runs_dir_override=runs_dir)
    score_test("run_structural", sweeps={"L8": sw_str_L8, "L0": sw_str_L0}, _test_only_runs_dir_override=runs_dir)

    res = analyze_gap(
        run_ids={"entities": "run_entities", "structural": "run_structural"},
        out_run_id="run_gap",
        runs_dir=runs_dir,
        B=500,
        print_table=False,
    )

    gap_file = runs_dir / "run_gap" / "gap.json"
    assert gap_file.exists()

    # (a) Assert select_best_single read from file
    with open(runs_dir / "run_entities" / "test_metadata.json", "r", encoding="utf-8") as f:
        meta_ent = json.load(f)
    expected_select_best = max(meta_ent["select_aurocs"]["L8"][f"single_tau_{tau}"] for tau in range(4))
    assert np.isclose(res["behaviors"]["entities"]["select_best_single"], expected_select_best, atol=1e-12)

    # (b) Entities D_L0 path: G != D_L8 for entities, G == D_L8 for structural
    ent_res = res["behaviors"]["entities"]
    str_res = res["behaviors"]["structural"]
    assert not np.isclose(ent_res["primary_gap_G"]["point_estimate"], ent_res["D_L8"]["point_estimate"], atol=1e-5), (
        "For entities with distinct L0, G must differ from D_L8"
    )
    assert np.isclose(
        ent_res["primary_gap_G"]["point_estimate"],
        ent_res["D_L8"]["point_estimate"] - ent_res["D_L0"]["point_estimate"],
        atol=1e-12,
    )
    assert np.isclose(
        str_res["primary_gap_G"]["point_estimate"],
        str_res["D_L8"]["point_estimate"],
        atol=1e-12,
    )

    # (c) Flag reads
    assert "flags" in ent_res
    assert "bias_G" in ent_res["flags"]
    assert "unconverged" in ent_res["flags"]
    assert "c_at_edge" in ent_res["flags"]
    assert "ceiling" in ent_res["flags"]
    assert "floor" in ent_res["flags"]


# ============================================================================
# Extra layers and K values test (Item 12)
# ============================================================================


def test_extra_sweeps_and_probes_do_not_alter_confirmatory_verdict() -> None:
    """Extra sweeps beyond L8/L0 and extra K values produce descriptive D only;

    assert confirmatory numbers and verdict text are byte-identical with and without them.
    """
    meta_str_base = make_behavior_test_metadata("structural", "run_str", n_clusters=20, recs_per_cluster=6, seed=42)
    meta_ent_base = make_behavior_test_metadata("entities", "run_ent", n_clusters=20, recs_per_cluster=6, seed=43)

    # Minimal version without descriptive probes or extra sweeps
    meta_str_min = json.loads(json.dumps(meta_str_base))
    meta_ent_min = json.loads(json.dumps(meta_ent_base))
    for meta in (meta_str_min, meta_ent_min):
        for layer in ("L8", "L0"):
            keep_probes = {"window_untied_K_4", "window_tied_K_4", "control_K_4", "single_tau_0"}
            meta["scores"][layer] = {k: v for k, v in meta["scores"][layer].items() if k in keep_probes}
            meta["aurocs"][layer] = {k: v for k, v in meta["aurocs"][layer].items() if k in keep_probes}
            meta["converged"][layer] = {k: v for k, v in meta["converged"][layer].items() if k in keep_probes}
            meta["c_at_edge"][layer] = {k: v for k, v in meta["c_at_edge"][layer].items() if k in keep_probes}

    # "Full" input includes an extra "L4" sweep and extra K=10 to ensure it is ignored
    meta_str_full = json.loads(json.dumps(meta_str_base))
    meta_ent_full = json.loads(json.dumps(meta_ent_base))
    for meta in (meta_str_full, meta_ent_full):
        y_arr = np.asarray(meta["y"], dtype=np.int64)
        n = len(y_arr)
        # Extra K=10 in L8 and L0
        for layer in ("L8", "L0"):
            meta["scores"][layer]["window_untied_K_10"] = (y_arr * 0.6).tolist()
            meta["scores"][layer]["window_tied_K_10"] = (y_arr * 0.4).tolist()
            meta["scores"][layer]["control_K_10"] = (np.zeros(n)).tolist()
            meta["scores"][layer]["control_samedoc_K_10"] = (np.zeros(n)).tolist()
            for pk in ("window_untied_K_10", "window_tied_K_10", "control_K_10", "control_samedoc_K_10"):
                meta["aurocs"][layer][pk] = 0.70
                meta["converged"][layer][pk] = True
                meta["c_at_edge"][layer][pk] = False
                meta["confirmatory"][layer][pk] = False
                meta["probe_type"][layer][pk] = "window_untied" if "untied" in pk else ("window_tied" if "tied" in pk else "control")

        # Extra sweep "L4"
        sw_l4 = make_synthetic_sweep_scores(y_arr, delta=0.5, seed=123, tau_star=0)
        sw_l4["window_untied_K_10"] = (y_arr * 0.6).tolist()
        sw_l4["window_tied_K_10"] = (y_arr * 0.4).tolist()
        sw_l4["control_K_10"] = (np.zeros(n)).tolist()
        sw_l4["control_samedoc_K_10"] = (np.zeros(n)).tolist()

        meta["scores"]["L4"] = sw_l4
        meta["tau_star"]["L4"] = 0
        meta["aurocs"]["L4"] = {p: 0.70 for p in sw_l4}
        meta["converged"]["L4"] = {p: True for p in sw_l4}
        meta["c_at_edge"]["L4"] = {p: False for p in sw_l4}
        meta["confirmatory"]["L4"] = {p: False for p in sw_l4}
        meta["probe_type"]["L4"] = {
            p: ("single" if p.startswith("single_tau") else p.split("_")[0])
            for p in sw_l4
        }
        meta["select_aurocs"]["L4"] = {p: 0.70 for p in sw_l4}
        meta["select_aurocs_by_tau"]["L4"] = {f"single_tau_{t}": 0.70 for t in range(8)}

    res_full = analyze_metadata({"structural": meta_str_full, "entities": meta_ent_full}, B=300, seed=42)
    res_min = analyze_metadata({"structural": meta_str_min, "entities": meta_ent_min}, B=300, seed=42)

    # Verdict text must be byte-identical
    assert res_full["verdict"]["text"] == res_min["verdict"]["text"]

    # Confirmatory primary and secondary gaps must be byte-identical
    for b in ("structural", "entities"):
        assert res_full["behaviors"][b]["primary_gap_G"] == res_min["behaviors"][b]["primary_gap_G"]
        assert res_full["behaviors"][b]["secondary_gap_S"] == res_min["behaviors"][b]["secondary_gap_S"]
        assert res_full["behaviors"][b]["D_L8"] == res_min["behaviors"][b]["D_L8"]
        assert res_full["behaviors"][b]["D_L0"] == res_min["behaviors"][b]["D_L0"]
