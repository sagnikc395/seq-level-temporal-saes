"""Unit and gate tests for Benjamini-Hochberg reader and candidate counts (Prompt 26).

Covers Gates G-A through G-H:
  G-A: reader G and S at K=4 equal gap's primary_gap_G and secondary_gap_S exactly
  G-B: BH known answers: ties, monotonicity, q <= 1, order preservation, m = 1 gives q = p
  G-C: m fixed: missing score raises, extra bh label raises, absent/out-of-range bh_q raises, B < MIN_B raises
  G-D: determinism: identical JSON output except git_head
  G-E: candidate counts: invariant to extra tau > 3 columns
  G-F: leak scanner on full output, no verdict strings, no overwrite, missing TEST_READ raises
  G-G: entities uses D0_K: G_K(entities) == D8_K - D0_K and differs from structural
  G-H: primary_family restriction and missing K sweeps raise
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from stsae.measure import gap
from stsae.measure.bh_report import (
    benjamini_hochberg,
    bootstrap_p_value,
    derive_candidate_counts,
    run_bh_report,
)
from stsae.measure.control_report import validate_no_leak_or_verdict_strings
from stsae.measure.extract import compute_file_sha256
from stsae.measure.gap import fast_auroc


# ============================================================================
# Helpers to generate synthetic fixtures
# ============================================================================


def make_synthetic_sweep_scores(
    y: np.ndarray,
    delta: float = 0.5,
    seed: int = 42,
    tau_star: int = 0,
) -> dict[str, list[float]]:
    """Generate synthetic test scores for all probe names across K in {2, 4, 6, 8}."""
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
    for K in (2, 6, 8):
        scores[f"window_untied_K_{K}"] = (base + 0.2 * y).tolist()
        scores[f"window_tied_K_{K}"] = (base + 0.05 * y).tolist()
        scores[f"control_K_{K}"] = (rng.randn(n) * 0.5).tolist()
        scores[f"control_samedoc_K_{K}"] = (rng.randn(n) * 0.5).tolist()
    for tau in range(1, 8):
        name = f"single_tau_{tau}"
        if name not in scores:
            scores[name] = (base + rng.randn(n) * 0.2).tolist()

    return scores


def make_synthetic_behavior_metadata(
    behavior: str,
    run_id: str,
    n_clusters: int = 20,
    recs_per_cluster: int = 6,
    seed: int = 42,
    select_best_single: float = 0.75,
    l0_signal: float = 0.4,
) -> dict[str, Any]:
    """Generate valid test_metadata.json structure for one behavior."""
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
    select_aurocs_map: dict[str, dict[str, float]] = {}
    select_aurocs_by_tau_map: dict[str, dict[str, float]] = {}

    for layer in ("L8", "L0"):
        t_star = 0
        tau_star_map[layer] = t_star
        delta = 0.8 if layer == "L8" else l0_signal
        sw_scores = make_synthetic_sweep_scores(
            np.asarray(y), delta=delta, seed=seed + (100 if layer == "L8" else 200), tau_star=t_star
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
        select_aurocs_map[layer] = {
            f"single_tau_{tau}": select_best_single - 0.02 * tau for tau in range(4)
        }
        select_aurocs_by_tau_map[layer] = {
            str(tau): select_best_single - 0.02 * tau for tau in range(4)
        }

    return {
        "run_id": run_id,
        "timestamp": "2026-11-10T12:00:00Z",
        "seed": seed,
        "record_key": record_keys,
        "cluster": clusters,
        "pair": pairs,
        "y": y,
        "split": split,
        "tau_star": tau_star_map,
        "scores": scores,
        "converged": converged_map,
        "c_at_edge": c_at_edge_map,
        "confirmatory": confirmatory_map,
        "probe_type": probe_type_map,
        "select_aurocs": select_aurocs_map,
        "select_aurocs_by_tau": select_aurocs_by_tau_map,
    }


def make_test_freeze(
    freeze_path: Path,
    freeze_id: str = "v1_test",
    bh_q: float = 0.05,
    bootstrap_B: int = 10000,
    bootstrap_seed: int = 20261111,
    bh_family: list[str] | None = None,
    primary_family: list[str] | None = None,
    k_values: list[int] | None = None,
    hooks: list[int] | None = None,
    tau_max: int = 7,
) -> Path:
    """Write valid FREEZE YAML file for tests."""
    data = {
        "freeze_id": freeze_id,
        "bootstrap_B": bootstrap_B,
        "bootstrap_seed": bootstrap_seed,
        "bh_q": bh_q,
        "primary_family": primary_family or ["structural", "entities"],
        "bh_family": bh_family or ["G_K2", "G_K6", "G_K8"],
        "k_values": k_values or [2, 4, 6, 8],
        "hooks": hooks or [0, 4, 9, 11],
        "tau_max": tau_max,
    }
    with open(freeze_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f)
    return freeze_path


def setup_synthetic_test_environment(
    tmp_path: Path,
    freeze_id: str = "v1_test",
    bootstrap_B: int = 10000,
    bootstrap_seed: int = 20261111,
    bh_q: float = 0.05,
    l0_signal_entities: float = 0.4,
) -> tuple[Path, Path, str, str]:
    """Setup full fixture directory tree with metadata, gap.json, and freeze file."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    freeze_path = tmp_path / "FREEZE.yaml"
    make_test_freeze(
        freeze_path=freeze_path,
        freeze_id=freeze_id,
        bh_q=bh_q,
        bootstrap_B=bootstrap_B,
        bootstrap_seed=bootstrap_seed,
    )

    metadata_dict = {}
    for b in ("structural", "entities"):
        r_id = f"s1-{b}-{freeze_id}"
        b_dir = runs_dir / r_id
        b_dir.mkdir(parents=True, exist_ok=True)

        # Write completed TEST_READ ledger
        with open(b_dir / "TEST_READ", "w", encoding="utf-8") as f:
            f.write(f"TEST_READ started 2026-11-10T00:00:00Z\n")
            f.write(f"TEST_READ completed 2026-11-10T00:01:00Z\n")

        sig = l0_signal_entities if b == "entities" else 0.0
        meta = make_synthetic_behavior_metadata(
            behavior=b,
            run_id=r_id,
            seed=42 if b == "structural" else 43,
            l0_signal=sig,
        )
        with open(b_dir / "test_metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        metadata_dict[b] = meta

    # Run gap analysis to produce gap.json
    gap_run_id = f"s1-gap-{freeze_id}"
    gap_res = gap.analyze_metadata(
        metadata_by_behavior=metadata_dict,
        out_run_id=gap_run_id,
        B=bootstrap_B,
        seed=bootstrap_seed,
    )
    gap_dir = runs_dir / gap_run_id
    gap_dir.mkdir(parents=True, exist_ok=True)
    with open(gap_dir / "gap.json", "w", encoding="utf-8") as f:
        json.dump(gap_res, f, indent=2)

    return runs_dir, freeze_path, freeze_id, gap_run_id


# ============================================================================
# Gate G-A: K=4 Cross-check equality against gap.py
# ============================================================================


def test_gate_g_a_reader_k4_equals_gap_exactly(tmp_path: Path):
    """Gate G-A: Reader's G(K=4) and S(K=4) equal gap's primary_gap_G and secondary_gap_S point and CIs exactly."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(
        tmp_path, bootstrap_B=10000, bootstrap_seed=20261111
    )

    with open(runs_dir / gap_run_id / "gap.json", "r", encoding="utf-8") as f:
        gap_json = json.load(f)

    out_run_id = f"s1-bh-{freeze_id}"
    bh_out = run_bh_report(
        freeze_id=freeze_id,
        out_run_id=out_run_id,
        gap_run_id=gap_run_id,
        freeze_path=freeze_path,
        runs_dir=runs_dir,
    )

    # Cross-checks for structural
    struct_gap_G = gap_json["behaviors"]["structural"]["primary_gap_G"]
    struct_gap_S = gap_json["behaviors"]["structural"]["secondary_gap_S"]
    struct_cc_G = bh_out["cross_checks"]["structural"]["G_K4"]
    struct_cc_S = bh_out["cross_checks"]["structural"]["S_K4"]

    assert abs(struct_cc_G["point"] - struct_gap_G["point_estimate"]) < 1e-12
    assert abs(struct_cc_G["ci_2_5"] - struct_gap_G["ci_2_5"]) < 1e-12
    assert abs(struct_cc_G["ci_97_5"] - struct_gap_G["ci_97_5"]) < 1e-12
    assert abs(struct_cc_S["point"] - struct_gap_S["point_estimate"]) < 1e-12
    assert abs(struct_cc_S["ci_2_5"] - struct_gap_S["ci_2_5"]) < 1e-12
    assert abs(struct_cc_S["ci_97_5"] - struct_gap_S["ci_97_5"]) < 1e-12

    # Cross-checks for entities
    ent_gap_G = gap_json["behaviors"]["entities"]["primary_gap_G"]
    ent_gap_S = gap_json["behaviors"]["entities"]["secondary_gap_S"]
    ent_cc_G = bh_out["cross_checks"]["entities"]["G_K4"]
    ent_cc_S = bh_out["cross_checks"]["entities"]["S_K4"]

    assert abs(ent_cc_G["point"] - ent_gap_G["point_estimate"]) < 1e-12
    assert abs(ent_cc_G["ci_2_5"] - ent_gap_G["ci_2_5"]) < 1e-12
    assert abs(ent_cc_G["ci_97_5"] - ent_gap_G["ci_97_5"]) < 1e-12
    assert abs(ent_cc_S["point"] - ent_gap_S["point_estimate"]) < 1e-12
    assert abs(ent_cc_S["ci_2_5"] - ent_gap_S["ci_2_5"]) < 1e-12
    assert abs(ent_cc_S["ci_97_5"] - ent_gap_S["ci_97_5"]) < 1e-12


def test_gate_g_a_defect_injection_mismatch_raises(tmp_path: Path):
    """Gate G-A Defect Injection: If gap.json values do not match computed K=4 stats, raises ValueError."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(
        tmp_path, bootstrap_B=10000, bootstrap_seed=20261111
    )

    gap_file = runs_dir / gap_run_id / "gap.json"
    with open(gap_file, "r", encoding="utf-8") as f:
        corrupted_gap = json.load(f)

    # Inject defect: corrupt point estimate in gap.json
    corrupted_gap["behaviors"]["structural"]["primary_gap_G"]["point_estimate"] += 0.05
    with open(gap_file, "w", encoding="utf-8") as f:
        json.dump(corrupted_gap, f, indent=2)

    with pytest.raises(ValueError, match="Cross-check mismatch for structural primary_gap_G.point"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=f"s1-bh-{freeze_id}",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


# ============================================================================
# Gate G-B: Benjamini-Hochberg known answers
# ============================================================================


def test_gate_g_b_bh_properties_and_known_answers():
    """Gate G-B: BH known answers, ties, monotonicity in sorted order, q <= 1, original order preserved, m=1."""
    # 1. m = 1 gives q = p
    assert benjamini_hochberg([0.42]) == [0.42]
    assert benjamini_hochberg([0.0]) == [0.0]
    assert benjamini_hochberg([1.0]) == [1.0]

    # 2. Textbook case with ties
    p_ties = [0.01, 0.01, 0.05]
    # m = 3
    # rank 3 (p=0.05): (3/3)*0.05 = 0.05
    # rank 2 (p=0.01): (3/2)*0.01 = 0.015 -> min(0.05, 0.015) = 0.015
    # rank 1 (p=0.01): (3/1)*0.01 = 0.03  -> min(0.015, 0.03) = 0.015
    q_ties = benjamini_hochberg(p_ties)
    assert np.allclose(q_ties, [0.015, 0.015, 0.05])

    # 3. Monotonicity in sorted order & all q <= 1.0
    rng = np.random.RandomState(42)
    p_random = rng.uniform(0.001, 0.999, size=20).tolist()
    q_random = benjamini_hochberg(p_random)
    assert all(q <= 1.0 for q in q_random)
    assert all(q >= 0.0 for q in q_random)

    # Sort p and check that sorted q is non-decreasing
    sorted_pairs = sorted(zip(p_random, q_random), key=lambda x: x[0])
    sorted_q = [pair[1] for pair in sorted_pairs]
    for i in range(len(sorted_q) - 1):
        assert sorted_q[i] <= sorted_q[i + 1] + 1e-12

    # 4. Original order preserved
    p_permuted = [0.05, 0.01, 0.03]
    q_permuted = benjamini_hochberg(p_permuted)
    # sorted: 0.01 (rank 1), 0.03 (rank 2), 0.05 (rank 3)
    # rank 3 (p=0.05): (3/3)*0.05 = 0.05
    # rank 2 (p=0.03): (3/2)*0.03 = 0.045
    # rank 1 (p=0.01): (3/1)*0.01 = 0.03 -> min(0.045, 0.03) = 0.03
    # original order: p[0]=0.05 -> q=0.05; p[1]=0.01 -> q=0.03; p[2]=0.03 -> q=0.045
    assert np.allclose(q_permuted, [0.05, 0.03, 0.045])

    # 5. Cap at 1.0
    p_high = [0.8, 0.9, 0.95]
    q_high = benjamini_hochberg(p_high)
    assert all(q <= 1.0 for q in q_high)
    assert np.allclose(q_high, [0.95, 0.95, 0.95])
    p_capped = [0.9, 1.0, 1.0]
    q_capped = benjamini_hochberg(p_capped)
    assert np.allclose(q_capped, [1.0, 1.0, 1.0])


# ============================================================================
# Gate G-C: m fixed from FREEZE fail-closed
# ============================================================================


def test_gate_g_c_missing_family_member_raises(tmp_path: Path):
    """Gate G-C Defect Injection: A missing score in test_metadata.json raises ValueError (never shrinks m)."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    # Inject defect: remove window_untied_K_6 from L8 scores in structural
    struct_meta_path = runs_dir / f"s1-structural-{freeze_id}" / "test_metadata.json"
    with open(struct_meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    del meta["scores"]["L8"]["window_untied_K_6"]
    with open(struct_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with pytest.raises(ValueError, match="Missing required probe 'window_untied_K_6' in sweep 'L8'"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=f"s1-bh-{freeze_id}",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


def test_gate_g_c_extra_bh_family_label_raises(tmp_path: Path):
    """Gate G-C Defect Injection: Extra or invalid label in bh_family raises ValueError."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    with open(freeze_path, "r", encoding="utf-8") as f:
        freeze_data = yaml.safe_load(f)

    # Inject defect: add invalid label to bh_family
    freeze_data["bh_family"].append("G_K10")
    with open(freeze_path, "w", encoding="utf-8") as f:
        yaml.dump(freeze_data, f)

    with pytest.raises(ValueError, match="bh_family contains invalid label 'G_K10'"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=f"s1-bh-{freeze_id}",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


def test_gate_g_c_empty_bh_family_raises(tmp_path: Path):
    """Gate G-C / Part C Defect Injection: Empty bh_family raises ValueError."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    with open(freeze_path, "r", encoding="utf-8") as f:
        freeze_data = yaml.safe_load(f)

    freeze_data["bh_family"] = []
    with open(freeze_path, "w", encoding="utf-8") as f:
        yaml.dump(freeze_data, f)

    with pytest.raises(ValueError, match="bh_family cannot be empty"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=f"s1-bh-{freeze_id}",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


def test_gate_g_c_duplicate_bh_family_raises(tmp_path: Path):
    """Gate G-C / Part C Defect Injection: Duplicate labels in bh_family raise ValueError."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    with open(freeze_path, "r", encoding="utf-8") as f:
        freeze_data = yaml.safe_load(f)

    freeze_data["bh_family"] = ["G_K2", "G_K2", "G_K6", "S_K4"]
    with open(freeze_path, "w", encoding="utf-8") as f:
        yaml.dump(freeze_data, f)

    with pytest.raises(ValueError, match="bh_family contains duplicate labels"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=f"s1-bh-{freeze_id}",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


def test_gate_g_c_invalid_bh_q_raises(tmp_path: Path):
    """Gate G-C Defect Injection: Absent or out-of-range bh_q raises ValueError."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    with open(freeze_path, "r", encoding="utf-8") as f:
        freeze_data = yaml.safe_load(f)

    # Defect 1: absent bh_q
    freeze_missing_q = copy.deepcopy(freeze_data)
    del freeze_missing_q["bh_q"]
    with open(freeze_path, "w", encoding="utf-8") as f:
        yaml.dump(freeze_missing_q, f)

    with pytest.raises(ValueError, match="Missing required freeze key 'bh_q'"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=f"s1-bh-{freeze_id}",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )

    # Defect 2: bh_q <= 0
    freeze_data["bh_q"] = 0.0
    with open(freeze_path, "w", encoding="utf-8") as f:
        yaml.dump(freeze_data, f)
    with pytest.raises(ValueError, match="bh_q must be strictly in"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=f"s1-bh-{freeze_id}",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )

    # Defect 3: bh_q >= 1
    freeze_data["bh_q"] = 1.0
    with open(freeze_path, "w", encoding="utf-8") as f:
        yaml.dump(freeze_data, f)
    with pytest.raises(ValueError, match="bh_q must be strictly in"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=f"s1-bh-{freeze_id}",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


def test_gate_g_c_bootstrap_b_less_than_min_raises(tmp_path: Path):
    """Gate G-C Defect Injection: bootstrap_B < gap.MIN_B raises ValueError."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    with open(freeze_path, "r", encoding="utf-8") as f:
        freeze_data = yaml.safe_load(f)

    freeze_data["bootstrap_B"] = gap.MIN_B - 1
    with open(freeze_path, "w", encoding="utf-8") as f:
        yaml.dump(freeze_data, f)

    with pytest.raises(ValueError, match="is less than MIN_B"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=f"s1-bh-{freeze_id}",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


# ============================================================================
# Gate G-D: Determinism
# ============================================================================


def test_gate_g_d_determinism(tmp_path: Path):
    """Gate G-D: Two runs on identical inputs produce byte-identical bh.json (excluding git_head)."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    out1 = run_bh_report(
        freeze_id=freeze_id,
        out_run_id="out1",
        gap_run_id=gap_run_id,
        freeze_path=freeze_path,
        runs_dir=runs_dir,
    )
    (runs_dir / gap_run_id / "BH_READ").unlink()  # Prompt 30: BH_READ is one-shot per gap run; remove for the second call
    out2 = run_bh_report(
        freeze_id=freeze_id,
        out_run_id="out2",
        gap_run_id=gap_run_id,
        freeze_path=freeze_path,
        runs_dir=runs_dir,
    )

    with open(runs_dir / "out1" / "bh.json", "r", encoding="utf-8") as f:
        json1 = json.load(f)
    with open(runs_dir / "out2" / "bh.json", "r", encoding="utf-8") as f:
        json2 = json.load(f)

    # Exclude git_head for comparison
    json1.pop("git_head", None)
    json2.pop("git_head", None)

    assert json1 == json2


# ============================================================================
# Gate G-E: Candidate counts block invariants
# ============================================================================


def test_gate_g_e_candidate_counts_invariant_to_extra_tau(tmp_path: Path):
    """Gate G-E: candidate_counts values are derived and invariant to adding tau > 3 columns."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    out_base = run_bh_report(
        freeze_id=freeze_id,
        out_run_id="out_base",
        gap_run_id=gap_run_id,
        freeze_path=freeze_path,
        runs_dir=runs_dir,
    )
    cc_base = out_base["candidate_counts"]
    (runs_dir / gap_run_id / "BH_READ").unlink()  # Prompt 30: BH_READ is one-shot per gap run; remove for the second call

    # Verify exact base candidate counts derived from metadata and freeze
    assert cc_base["single_offsets"] == 4
    assert cc_base["control_candidates_in_max"] == 1
    assert cc_base["tau_star_selection_pool"] == 4
    assert cc_base["k_fitted"] == 4
    assert cc_base["k_confirmatory"] == 1
    assert cc_base["hooks_extracted"] == 4
    assert cc_base["hooks_confirmatory"] == 1
    assert cc_base["behaviors_considered_to_confirmatory"] == "5 candidates considered -> 2 confirmatory"
    assert cc_base["bh_family_members_m"] == 6

    # Add extra descriptive tau columns (tau 8..15) into metadata
    for b in ("structural", "entities"):
        meta_path = runs_dir / f"s1-{b}-{freeze_id}" / "test_metadata.json"
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        for tau in range(8, 16):
            meta["scores"]["L8"][f"single_tau_{tau}"] = [0.5] * len(meta["y"])
            meta["scores"]["L0"][f"single_tau_{tau}"] = [0.5] * len(meta["y"])
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    out_extra = run_bh_report(
        freeze_id=freeze_id,
        out_run_id="out_extra",
        gap_run_id=gap_run_id,
        freeze_path=freeze_path,
        runs_dir=runs_dir,
    )
    cc_extra = out_extra["candidate_counts"]

    assert cc_base == cc_extra


def test_gate_g_e_missing_confirmatory_tau_raises(tmp_path: Path):
    """Gate G-E Must-Fail: Removing a single_tau_N column with N <= 3 makes reader raise ValueError."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    # Inject defect: remove single_tau_2 from L8 metadata in structural
    struct_meta_path = runs_dir / f"s1-structural-{freeze_id}" / "test_metadata.json"
    with open(struct_meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    del meta["scores"]["L8"]["single_tau_2"]
    with open(struct_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with pytest.raises(ValueError, match="L8 metadata must contain exactly 4 confirmatory single_tau columns"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id="out_missing_tau",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


# ============================================================================
# Gate G-F: Leak scanner, no overwrite, missing TEST_READ
# ============================================================================


def test_gate_g_f_leak_scanner_and_no_overwrite(tmp_path: Path):
    """Gate G-F: Leak scanner validates full output; overwrite refused; missing TEST_READ raises."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    out_run_id = f"s1-bh-{freeze_id}"
    out = run_bh_report(
        freeze_id=freeze_id,
        out_run_id=out_run_id,
        gap_run_id=gap_run_id,
        freeze_path=freeze_path,
        runs_dir=runs_dir,
    )

    # 1. Full output passes leak scanner
    validate_no_leak_or_verdict_strings(out)

    # 2. Defect injection: leak scanner catches forbidden strings/keys
    corrupted_out = copy.deepcopy(out)
    corrupted_out["family_results"][0]["raw_p"] = 0.05
    with pytest.raises(ValueError, match="Forbidden key 'raw_p'"):
        validate_no_leak_or_verdict_strings(corrupted_out)

    corrupted_out2 = copy.deepcopy(out)
    corrupted_out2["verdict_leak"] = "TEST_PASSED"
    with pytest.raises(ValueError, match="Forbidden substring 'PASS'"):
        validate_no_leak_or_verdict_strings(corrupted_out2)

    # 3. Refuse overwrite
    with pytest.raises(FileExistsError, match="already exists at"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=out_run_id,
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )

    # 4. Missing TEST_READ raises RuntimeError
    struct_ledger = runs_dir / f"s1-structural-{freeze_id}" / "TEST_READ"
    struct_ledger.unlink()
    with pytest.raises(RuntimeError, match="TEST_READ ledger missing or incomplete"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id="another_out",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


# ============================================================================
# Gate G-G: Entities uses D0_K
# ============================================================================


def test_gate_g_g_entities_uses_d0_k(tmp_path: Path):
    """Gate G-G: For entities where L0 carries signal, G_K(entities) == D8_K - D0_K and differs from structural."""
    # Setup environment where entities has substantial L0 signal
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(
        tmp_path, l0_signal_entities=0.6
    )

    out = run_bh_report(
        freeze_id=freeze_id,
        out_run_id=f"s1-bh-{freeze_id}",
        gap_run_id=gap_run_id,
        freeze_path=freeze_path,
        runs_dir=runs_dir,
    )

    ent_results = {res["label"]: res["point"] for res in out["family_results"] if res["behavior"] == "entities"}

    # Manually compute D8_K and D0_K from entities test_metadata.json
    ent_meta_path = runs_dir / f"s1-entities-{freeze_id}" / "test_metadata.json"
    with open(ent_meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    y = np.asarray(meta["y"], dtype=np.int64)
    t8 = meta["tau_star"]["L8"]
    t0 = meta["tau_star"]["L0"]

    for K in (2, 6, 8):
        lbl = f"G_K{K}"
        # L8 D
        auc_win8 = fast_auroc(y, np.asarray(meta["scores"]["L8"][f"window_untied_K_{K}"]))
        auc_ctrl8 = fast_auroc(y, np.asarray(meta["scores"]["L8"][f"control_K_{K}"]))
        auc_single8 = fast_auroc(y, np.asarray(meta["scores"]["L8"][f"single_tau_{t8}"]))
        d8 = auc_win8 - max(auc_single8, auc_ctrl8)

        # L0 D
        auc_win0 = fast_auroc(y, np.asarray(meta["scores"]["L0"][f"window_untied_K_{K}"]))
        auc_ctrl0 = fast_auroc(y, np.asarray(meta["scores"]["L0"][f"control_K_{K}"]))
        auc_single0 = fast_auroc(y, np.asarray(meta["scores"]["L0"][f"single_tau_{t0}"]))
        d0 = auc_win0 - max(auc_single0, auc_ctrl0)

        # Confirm L0 has non-zero signal
        assert abs(d0) > 1e-4

        expected_g = d8 - d0
        reported_g = ent_results[lbl]

        # Verify G_K(entities) == D8_K - D0_K to machine precision
        assert abs(reported_g - expected_g) < 1e-12

        # Verify it differs from the structural convention (d8 - 0.0)
        assert abs(reported_g - d8) > 1e-4


# ============================================================================
# Gate G-H: Prohibited behaviors and missing K sweeps raise
# ============================================================================


def test_gate_g_h_behavior_outside_primary_family_raises(tmp_path: Path):
    """Gate G-H Defect Injection: Asking for a behavior outside primary_family raises ValueError."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    with open(freeze_path, "r", encoding="utf-8") as f:
        freeze_data = yaml.safe_load(f)

    # Inject defect: add langswitch to primary_family
    freeze_data["primary_family"] = ["structural", "entities", "langswitch"]
    with open(freeze_path, "w", encoding="utf-8") as f:
        yaml.dump(freeze_data, f)

    with pytest.raises(ValueError, match="primary_family must be exactly"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=f"s1-bh-{freeze_id}",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


def test_gate_g_h_metadata_missing_k_sweeps_raises(tmp_path: Path):
    """Gate G-H Defect Injection: Missing K sweeps in {2, 6, 8} at L8 or L0 raises ValueError."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    ent_meta_path = runs_dir / f"s1-entities-{freeze_id}" / "test_metadata.json"
    with open(ent_meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Inject defect: remove control_K_8 from L0 sweep
    del meta["scores"]["L0"]["control_K_8"]
    with open(ent_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with pytest.raises(ValueError, match="Missing required probe 'control_K_8' in sweep 'L0'"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=f"s1-bh-{freeze_id}",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


# ============================================================================
# Prompt 28 Part A: gap.json seed and B equality against FREEZE
# ============================================================================


def test_gap_seed_mismatch_raises(tmp_path: Path):
    """Part A: gap.json with a different seed raises ValueError naming both values."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(
        tmp_path, bootstrap_B=10000, bootstrap_seed=20261111
    )

    gap_file = runs_dir / gap_run_id / "gap.json"
    with open(gap_file, "r", encoding="utf-8") as f:
        gap_json = json.load(f)
    gap_json["seed"] = 9999
    with open(gap_file, "w", encoding="utf-8") as f:
        json.dump(gap_json, f, indent=2)

    with pytest.raises(ValueError, match="gap.json seed=9999 != freeze bootstrap_seed=20261111"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id="out_bad_seed",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


def test_gap_b_mismatch_raises(tmp_path: Path):
    """Part A: gap.json with a different B raises ValueError naming both values."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(
        tmp_path, bootstrap_B=10000, bootstrap_seed=20261111
    )

    gap_file = runs_dir / gap_run_id / "gap.json"
    with open(gap_file, "r", encoding="utf-8") as f:
        gap_json = json.load(f)
    gap_json["B"] = 20000
    with open(gap_file, "w", encoding="utf-8") as f:
        json.dump(gap_json, f, indent=2)

    with pytest.raises(ValueError, match="gap.json B=20000 != freeze bootstrap_B=10000"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id="out_bad_b",
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )


def test_gap_seed_b_match_passes(tmp_path: Path):
    """Part A: gap.json with matching seed and B passes without error."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(
        tmp_path, bootstrap_B=10000, bootstrap_seed=20261111
    )

    out = run_bh_report(
        freeze_id=freeze_id,
        out_run_id="out_match",
        gap_run_id=gap_run_id,
        freeze_path=freeze_path,
        runs_dir=runs_dir,
    )
    assert out["seed"] == 20261111
    assert out["B"] == 10000


# ============================================================================
# Prompt 28 Part D1: bootstrap_p_value pure helper and tests
# ============================================================================


def test_d1_bootstrap_p_value_hand_computed():
    """Part D1: Hand-computed p-value tests for bootstrap_p_value."""
    # samples [-0.1, 0.0, 0.2, 0.3]: 2 values <= 0, n = 4 -> (1 + 2) / (4 + 1) = 3 / 5 = 0.6
    assert abs(bootstrap_p_value([-0.1, 0.0, 0.2, 0.3]) - 0.6) < 1e-12

    # all positive n=9999: 0 values <= 0, n = 9999 -> (1 + 0) / (9999 + 1) = 1 / 10000 = 1e-4
    assert abs(bootstrap_p_value([0.1] * 9999) - 0.0001) < 1e-12

    # all non-positive n=10: 10 values <= 0, n = 10 -> (1 + 10) / (10 + 1) = 1.0
    assert abs(bootstrap_p_value([-0.5] * 10) - 1.0) < 1e-12

    # empty samples raises ValueError
    with pytest.raises(ValueError, match="Cannot compute bootstrap p-value from empty samples"):
        bootstrap_p_value([])


def test_d1_monkeypatch_bootstrap_p_value_used_in_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Part D1: Monkeypatching bootstrap_p_value alters all output p-values (proves it is used)."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)

    sentinel_p = 0.123456
    # Prompt 30: the K=4 raw_p values are anchored to gap.json, so the sentinel is written there too;
    # the K=2/6/8 family p-values can then only be the sentinel if bootstrap_p_value is what produces them.
    gap_file = runs_dir / gap_run_id / "gap.json"
    with open(gap_file, "r", encoding="utf-8") as f:
        gap_sentinel = json.load(f)
    for b in ("structural", "entities"):
        gap_sentinel["behaviors"][b]["primary_gap_G"]["raw_p"] = sentinel_p
        gap_sentinel["behaviors"][b]["secondary_gap_S"]["raw_p"] = sentinel_p
    with open(gap_file, "w", encoding="utf-8") as f:
        json.dump(gap_sentinel, f, indent=2)
    monkeypatch.setattr("stsae.measure.bh_report.bootstrap_p_value", lambda s: sentinel_p)

    out = run_bh_report(
        freeze_id=freeze_id,
        out_run_id="out_p_mp",
        gap_run_id=gap_run_id,
        freeze_path=freeze_path,
        runs_dir=runs_dir,
    )
    for res in out["family_results"]:
        assert abs(res["p_value"] - sentinel_p) < 1e-12


# ============================================================================
# Prompt 28 Part D2: Single-class replicates and n_skipped_replicates
# ============================================================================


def make_3cluster_behavior_metadata(
    behavior: str,
    run_id: str,
    seed: int = 42,
    l0_signal: float = 0.4,
) -> dict[str, Any]:
    """Generate 3-cluster metadata where cluster C0 has all positives and C1, C2 have all negatives.

    Produces ~33% single-class replicates when resampling 3 clusters with replacement.
    """
    clusters = ["c0"] * 10 + ["c1"] * 5 + ["c2"] * 5
    y = [1] * 10 + [0] * 10
    n = len(y)
    record_keys = [f"rec_{i:04d}" for i in range(n)]
    pairs = [f"pair_{i // 2:04d}" for i in range(n)]
    split = ["test"] * n

    scores: dict[str, dict[str, list[float]]] = {}
    tau_star_map: dict[str, int] = {}
    converged_map: dict[str, dict[str, bool]] = {}
    c_at_edge_map: dict[str, dict[str, bool]] = {}
    confirmatory_map: dict[str, dict[str, bool]] = {}
    probe_type_map: dict[str, dict[str, str]] = {}
    select_aurocs_map: dict[str, dict[str, float]] = {}
    select_aurocs_by_tau_map: dict[str, dict[str, float]] = {}

    for layer in ("L8", "L0"):
        t_star = 0
        tau_star_map[layer] = t_star
        delta = 0.8 if layer == "L8" else l0_signal
        sw_scores = make_synthetic_sweep_scores(
            np.asarray(y), delta=delta, seed=seed + (100 if layer == "L8" else 200), tau_star=t_star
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
        select_aurocs_map[layer] = {
            f"single_tau_{tau}": 0.80 - 0.02 * tau for tau in range(4)
        }
        select_aurocs_by_tau_map[layer] = {
            str(tau): 0.80 - 0.02 * tau for tau in range(4)
        }

    return {
        "run_id": run_id,
        "timestamp": "2026-11-10T12:00:00Z",
        "seed": seed,
        "record_key": record_keys,
        "cluster": clusters,
        "pair": pairs,
        "y": y,
        "split": split,
        "tau_star": tau_star_map,
        "scores": scores,
        "converged": converged_map,
        "c_at_edge": c_at_edge_map,
        "confirmatory": confirmatory_map,
        "probe_type": probe_type_map,
        "select_aurocs": select_aurocs_map,
        "select_aurocs_by_tau": select_aurocs_by_tau_map,
    }


def test_d2_single_class_replicates(tmp_path: Path):
    """Part D2: 3-cluster fixture produces single-class replicates, records n_skipped_replicates > 0, matches gap.json."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    freeze_id = "v1_3c"
    bootstrap_B = 10000
    bootstrap_seed = 20261111

    freeze_path = tmp_path / "FREEZE.yaml"
    make_test_freeze(
        freeze_path=freeze_path,
        freeze_id=freeze_id,
        bootstrap_B=bootstrap_B,
        bootstrap_seed=bootstrap_seed,
    )

    metadata_dict = {}
    for b in ("structural", "entities"):
        r_id = f"s1-{b}-{freeze_id}"
        b_dir = runs_dir / r_id
        b_dir.mkdir(parents=True, exist_ok=True)

        with open(b_dir / "TEST_READ", "w", encoding="utf-8") as f:
            f.write("TEST_READ started 2026-11-10T00:00:00Z\n")
            f.write("TEST_READ completed 2026-11-10T00:01:00Z\n")

        sig = 0.4 if b == "entities" else 0.0
        meta = make_3cluster_behavior_metadata(
            behavior=b,
            run_id=r_id,
            seed=42 if b == "structural" else 43,
            l0_signal=sig,
        )
        with open(b_dir / "test_metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        metadata_dict[b] = meta

    gap_run_id = f"s1-gap-{freeze_id}"
    gap_res = gap.analyze_metadata(
        metadata_by_behavior=metadata_dict,
        out_run_id=gap_run_id,
        B=bootstrap_B,
        seed=bootstrap_seed,
    )
    gap_dir = runs_dir / gap_run_id
    gap_dir.mkdir(parents=True, exist_ok=True)
    with open(gap_dir / "gap.json", "w", encoding="utf-8") as f:
        json.dump(gap_res, f, indent=2)

    out_run_id = f"s1-bh-{freeze_id}"
    out = run_bh_report(
        freeze_id=freeze_id,
        out_run_id=out_run_id,
        gap_run_id=gap_run_id,
        freeze_path=freeze_path,
        runs_dir=runs_dir,
    )

    # Assert n_skipped_replicates > 0 for both behaviors
    assert "n_skipped_replicates" in out
    skip_struct = out["n_skipped_replicates"]["structural"]
    skip_ent = out["n_skipped_replicates"]["entities"]
    assert skip_struct > 0, f"Expected single-class skips > 0, got {skip_struct}"
    assert skip_ent > 0, f"Expected single-class skips > 0, got {skip_ent}"

    # Also verified present in cross_checks
    assert out["cross_checks"]["structural"]["n_skipped_replicates"] == skip_struct
    assert out["cross_checks"]["entities"]["n_skipped_replicates"] == skip_ent

    # Verify reader matches gap.json at K=4 exactly
    with open(gap_dir / "gap.json", "r", encoding="utf-8") as f:
        gap_json = json.load(f)
    for b in ("structural", "entities"):
        assert np.isclose(out["cross_checks"][b]["G_K4"]["point"], gap_json["behaviors"][b]["primary_gap_G"]["point_estimate"], atol=1e-9)
        assert np.isclose(out["cross_checks"][b]["G_K4"]["ci_2_5"], gap_json["behaviors"][b]["primary_gap_G"]["ci_2_5"], atol=1e-9)
        assert np.isclose(out["cross_checks"][b]["G_K4"]["ci_97_5"], gap_json["behaviors"][b]["primary_gap_G"]["ci_97_5"], atol=1e-9)
        assert np.isclose(out["cross_checks"][b]["S_K4"]["point"], gap_json["behaviors"][b]["secondary_gap_S"]["point_estimate"], atol=1e-9)
        assert np.isclose(out["cross_checks"][b]["S_K4"]["ci_2_5"], gap_json["behaviors"][b]["secondary_gap_S"]["ci_2_5"], atol=1e-9)
        assert np.isclose(out["cross_checks"][b]["S_K4"]["ci_97_5"], gap_json["behaviors"][b]["secondary_gap_S"]["ci_97_5"], atol=1e-9)


# ============================================================================
# Prompt 28 Part D3: Leak scanner inside reader
# ============================================================================


def test_d3_leak_scanner_inside_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Part D3: Injecting 'PASS' via monkeypatch raises ValueError and writes NO bh.json / bh.json.tmp."""
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(tmp_path)
    out_run_id = f"s1-bh-{freeze_id}"

    # Monkeypatch derive_candidate_counts to inject the forbidden string 'PASS'
    orig_derive = derive_candidate_counts
    def patched_derive(*args, **kwargs):
        counts = orig_derive(*args, **kwargs)
        counts["injected_leak"] = "PASS"
        return counts

    monkeypatch.setattr("stsae.measure.bh_report.derive_candidate_counts", patched_derive)

    out_dir = runs_dir / out_run_id
    with pytest.raises(ValueError, match="Forbidden substring 'PASS'"):
        run_bh_report(
            freeze_id=freeze_id,
            out_run_id=out_run_id,
            gap_run_id=gap_run_id,
            freeze_path=freeze_path,
            runs_dir=runs_dir,
        )

    # Assert neither bh.json nor bh.json.tmp was written
    assert not (out_dir / "bh.json").exists()
    assert not (out_dir / "bh.json.tmp").exists()


# ============================================================================
# Prompt 30: close fail-open paths (exact anchors, BH_READ ledger, finite scores, strict ints, family m = 6)
# ============================================================================

import shutil  # noqa: E402

from stsae.measure.bh_report import ALLOWED_BH_LABELS  # noqa: E402

SMALL_B = 200  # tamper/ledger tests use a small B so each reader call is fast; MIN_B is patched in the fixtures


@pytest.fixture(scope="module")
def _small_env_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build one small-B fixture tree (metadata, gap.json, freeze) and reuse it by copying."""
    template = tmp_path_factory.mktemp("p30_small_env_template")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gap, "MIN_B", SMALL_B)
        setup_synthetic_test_environment(template, bootstrap_B=SMALL_B)
    return template


@pytest.fixture
def small_env(
    _small_env_template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, str, str]:
    monkeypatch.setattr(gap, "MIN_B", SMALL_B)
    work = tmp_path / "env"
    shutil.copytree(_small_env_template, work)
    return work / "runs", work / "FREEZE.yaml", "v1_test", "s1-gap-v1_test"


def _call_bh(env: tuple[Path, Path, str, str], out_run_id: str = "out_p30") -> dict[str, Any]:
    runs_dir, freeze_path, freeze_id, gap_run_id = env
    return run_bh_report(
        freeze_id=freeze_id,
        out_run_id=out_run_id,
        gap_run_id=gap_run_id,
        freeze_path=freeze_path,
        runs_dir=runs_dir,
    )


def _load(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _dump(path: Path, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _rewrite_freeze(freeze_path: Path, **updates: Any) -> None:
    data = yaml.safe_load(freeze_path.read_text(encoding="utf-8"))
    data.update(updates)
    freeze_path.write_text(yaml.dump(data), encoding="utf-8")


# ---- Part 1: exact K=4 cross-check ----------------------------------------


def test_p30_part1_k4_crosscheck_is_exact(small_env):
    """Part 1: a gap.json whose K=4 point is off by 1e-8 must raise (np.isclose default rtol let it pass)."""
    runs_dir, _, _, gap_run_id = small_env
    gap_file = runs_dir / gap_run_id / "gap.json"
    gap_json = _load(gap_file)
    gap_json["behaviors"]["structural"]["primary_gap_G"]["point_estimate"] += 1e-8
    _dump(gap_file, gap_json)

    with pytest.raises(ValueError, match="Cross-check mismatch for structural primary_gap_G.point"):
        _call_bh(small_env)


# ---- Part 2: anchors for every member the reader computes -----------------


def _anchor_paths() -> list[tuple[str, ...]]:
    paths: list[tuple[str, ...]] = []
    for b in ("structural", "entities"):
        for block in ("primary_gap_G", "secondary_gap_S"):
            for field in ("point_estimate", "ci_2_5", "ci_97_5", "raw_p"):
                paths.append((b, block, field))
        paths.append((b, "skip_count"))
        for k in (2, 6, 8):
            for prefix in ("window_untied", "control"):
                for field in ("point_estimate", "ci_2_5", "ci_97_5"):
                    paths.append((b, "descriptive", f"{prefix}_K_{k}", field))
    return paths


def test_p30_part2_untampered_fixture_passes(small_env):
    """Part 2: the untampered fixture passes all anchors."""
    out = _call_bh(small_env)
    assert out["m"] == 6


@pytest.mark.parametrize("path", _anchor_paths(), ids=lambda p: "/".join(p))
def test_p30_part2_tampered_anchor_raises(small_env, path: tuple[str, ...]):
    """Part 2: tampering any single anchored gap.json value raises ValueError, before the BH_READ ledger."""
    runs_dir, _, _, gap_run_id = small_env
    gap_file = runs_dir / gap_run_id / "gap.json"
    gap_json = _load(gap_file)
    node = gap_json["behaviors"]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = node[path[-1]] + (1 if path[-1] == "skip_count" else 1e-6)
    _dump(gap_file, gap_json)

    with pytest.raises(ValueError, match=f"Cross-check mismatch for {path[0]} "):
        _call_bh(small_env)
    assert not (runs_dir / gap_run_id / "BH_READ").exists()


def test_p30_part2_missing_anchor_value_raises(small_env):
    """Part 2: an anchored value absent from gap.json (None / missing key / missing descriptive entry) raises."""
    runs_dir, _, _, gap_run_id = small_env
    gap_file = runs_dir / gap_run_id / "gap.json"
    base = _load(gap_file)

    for mutate in (
        lambda g: g["behaviors"]["entities"]["primary_gap_G"].__setitem__("raw_p", None),
        lambda g: g["behaviors"]["structural"].pop("skip_count"),
        lambda g: g["behaviors"]["structural"]["descriptive"].pop("control_K_6"),
    ):
        tampered = copy.deepcopy(base)
        mutate(tampered)
        _dump(gap_file, tampered)
        with pytest.raises(ValueError, match="Cross-check mismatch"):
            _call_bh(small_env)
        assert not (runs_dir / gap_run_id / "BH_READ").exists()


# ---- Part 4: BH_READ one-shot ledger ---------------------------------------


def test_p30_part4_second_call_raises_and_ledger_contents(small_env):
    """Part 4: a second call on the same gap run raises ValueError naming BH_READ; ledger records the first read."""
    runs_dir, freeze_path, _, gap_run_id = small_env
    _call_bh(small_env, out_run_id="out_first")
    ledger = runs_dir / gap_run_id / "BH_READ"
    rec = _load(ledger)
    assert rec["status"] == "completed"
    assert rec["freeze_sha256"] == compute_file_sha256(freeze_path)
    assert rec["bh_family"] == ["G_K2", "G_K6", "G_K8"]
    assert rec["bh_q"] == 0.05
    assert rec["out_run_id"] == "out_first"
    assert "utc_time" in rec

    with pytest.raises(ValueError, match="BH already read for this gap run") as exc_info:
        _call_bh(small_env, out_run_id="out_second")
    assert "BH_READ" in str(exc_info.value)
    assert not (runs_dir / "out_second" / "bh.json").exists()
    assert _load(ledger)["out_run_id"] == "out_first"  # ledger untouched by the refused call


def test_p30_part4_validation_failure_leaves_no_ledger(small_env):
    """Part 4: a validation failure (missing K sweep) happens before the ledger and leaves no BH_READ."""
    runs_dir, _, freeze_id, gap_run_id = small_env
    ledger = runs_dir / gap_run_id / "BH_READ"

    meta_path = runs_dir / f"s1-structural-{freeze_id}" / "test_metadata.json"
    meta = _load(meta_path)
    del meta["scores"]["L8"]["window_untied_K_6"]
    _dump(meta_path, meta)
    with pytest.raises(ValueError, match="Missing required probe 'window_untied_K_6'"):
        _call_bh(small_env)
    assert not ledger.exists()


def test_p30_part4_failure_after_ledger_marks_crashed(small_env, monkeypatch: pytest.MonkeyPatch):
    """Part 4: a failure after the ledger exists rewrites status to 'crashed' with the exception name and re-raises."""
    runs_dir, _, _, gap_run_id = small_env

    def boom(_p: list[float]) -> list[float]:
        raise RuntimeError("injected post-ledger failure")

    monkeypatch.setattr("stsae.measure.bh_report.benjamini_hochberg", boom)
    with pytest.raises(RuntimeError, match="injected post-ledger failure"):
        _call_bh(small_env)

    rec = _load(runs_dir / gap_run_id / "BH_READ")
    assert rec["status"] == "crashed"
    assert rec["exception"] == "RuntimeError"
    assert not (runs_dir / "out_p30" / "bh.json").exists()

    # A crashed ledger still blocks a rerun until the lead removes it by hand
    with pytest.raises(ValueError, match="BH already read for this gap run"):
        _call_bh(small_env, out_run_id="out_retry")


# ---- Part 5: finite scores and lengths -------------------------------------


@pytest.mark.parametrize(
    "layer,column",
    [
        ("L8", "window_untied_K_6"),
        ("L8", "control_K_6"),
        ("L8", "window_tied_K_4"),
        ("L8", "single_tau_0"),
        ("L0", "single_tau_0"),
        ("L0", "window_untied_K_2"),
    ],
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_p30_part5_non_finite_score_raises(small_env, layer: str, column: str, bad: float):
    """Part 5: NaN or inf in any score column the reader uses raises ValueError naming behavior and column."""
    runs_dir, _, freeze_id, gap_run_id = small_env
    meta_path = runs_dir / f"s1-structural-{freeze_id}" / "test_metadata.json"
    meta = _load(meta_path)
    meta["scores"][layer][column][3] = bad
    _dump(meta_path, meta)

    with pytest.raises(ValueError, match=f"Behavior 'structural' score column '{layer}/{column}' contains non-finite"):
        _call_bh(small_env)
    assert not (runs_dir / gap_run_id / "BH_READ").exists()


@pytest.mark.parametrize("layer,column", [("L8", "window_untied_K_8"), ("L0", "control_K_2"), ("L8", "single_tau_0")])
def test_p30_part5_wrong_length_score_raises(small_env, layer: str, column: str):
    """Part 5: a score column whose length differs from len(y) raises ValueError naming behavior and column."""
    runs_dir, _, freeze_id, gap_run_id = small_env
    meta_path = runs_dir / f"s1-entities-{freeze_id}" / "test_metadata.json"
    meta = _load(meta_path)
    meta["scores"][layer][column] = meta["scores"][layer][column][:-1]
    _dump(meta_path, meta)

    with pytest.raises(ValueError, match=f"Behavior 'entities' score column '{layer}/{column}' has shape"):
        _call_bh(small_env)
    assert not (runs_dir / gap_run_id / "BH_READ").exists()


def test_p30_part5_bh_json_written_with_allow_nan_false(small_env, monkeypatch: pytest.MonkeyPatch):
    """Part 5: a NaN reaching the output is refused at write time (allow_nan=False); no bh.json is written."""
    runs_dir, _, _, gap_run_id = small_env
    orig_derive = derive_candidate_counts

    def nan_derive(*args, **kwargs):
        counts = orig_derive(*args, **kwargs)
        counts["injected_nan"] = float("nan")
        return counts

    monkeypatch.setattr("stsae.measure.bh_report.derive_candidate_counts", nan_derive)
    with pytest.raises(ValueError, match="not JSON compliant"):
        _call_bh(small_env)
    assert not (runs_dir / "out_p30" / "bh.json").exists()
    assert not (runs_dir / "out_p30" / "bh.json.tmp").exists()
    assert _load(runs_dir / gap_run_id / "BH_READ")["status"] == "crashed"


# ---- Part 6a: strict ints ---------------------------------------------------


@pytest.mark.parametrize(
    "key,bad",
    [
        ("bootstrap_seed", True),
        ("bootstrap_seed", 20261111.0),
        ("bootstrap_B", True),
        ("bootstrap_B", float(SMALL_B)),
    ],
)
def test_p30_part6a_freeze_bool_or_float_ints_raise(small_env, key: str, bad: Any):
    """Part 6a: bool or float bootstrap_seed / bootstrap_B in the freeze raise ValueError."""
    runs_dir, freeze_path, _, gap_run_id = small_env
    _rewrite_freeze(freeze_path, **{key: bad})
    with pytest.raises(ValueError, match="must be an int"):
        _call_bh(small_env)
    assert not (runs_dir / gap_run_id / "BH_READ").exists()


@pytest.mark.parametrize("key,bad", [("seed", 20261111.0), ("B", float(SMALL_B)), ("B", True)])
def test_p30_part6a_gap_json_float_or_bool_ints_raise(small_env, key: str, bad: Any):
    """Part 6a: float or bool seed / B in gap.json raise ValueError (int() used to coerce them silently)."""
    runs_dir, _, _, gap_run_id = small_env
    gap_file = runs_dir / gap_run_id / "gap.json"
    gap_json = _load(gap_file)
    gap_json[key] = bad
    _dump(gap_file, gap_json)
    with pytest.raises(ValueError, match="must be an int"):
        _call_bh(small_env)


def test_p30_part6a_gap_json_bool_seed_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Part 6a: gap.json seed=True equal to freeze seed 1 (True == 1) is refused, not coerced."""
    monkeypatch.setattr(gap, "MIN_B", SMALL_B)
    runs_dir, freeze_path, freeze_id, gap_run_id = setup_synthetic_test_environment(
        tmp_path, bootstrap_B=SMALL_B, bootstrap_seed=1
    )
    gap_file = runs_dir / gap_run_id / "gap.json"
    gap_json = _load(gap_file)
    assert gap_json["seed"] == 1
    gap_json["seed"] = True
    _dump(gap_file, gap_json)
    with pytest.raises(ValueError, match="must be an int"):
        run_bh_report(
            freeze_id=freeze_id, out_run_id="out_bool_seed", gap_run_id=gap_run_id,
            freeze_path=freeze_path, runs_dir=runs_dir,
        )


# ---- Part 6b: k_fitted consistency ------------------------------------------


def test_p30_part6b_k_fitted_differs_across_behaviors_raises():
    """Part 6b: derive_candidate_counts raises if k_fitted differs across behaviors."""
    y = np.tile([0, 1], 30)
    meta_a = make_synthetic_behavior_metadata("structural", "s1-structural-x", n_clusters=10, recs_per_cluster=6)
    meta_b = copy.deepcopy(meta_a)
    meta_b["scores"]["L8"]["window_untied_K_10"] = [0.0] * len(y)
    freeze = {"k_values": [2, 4, 6, 8], "hooks": [0, 4, 9, 11]}
    with pytest.raises(ValueError, match="k_fitted differs across behaviors"):
        derive_candidate_counts(freeze, {"structural": meta_a, "entities": meta_b}, m=6)


def test_p30_part6b_k_fitted_not_equal_to_freeze_k_values_raises():
    """Part 6b: derive_candidate_counts raises if k_fitted != len(freeze k_values); equal case passes."""
    meta = make_synthetic_behavior_metadata("structural", "s1-structural-x", n_clusters=10, recs_per_cluster=6)
    ok = derive_candidate_counts(
        {"k_values": [2, 4, 6, 8], "hooks": [0, 4, 9, 11]}, {"structural": meta, "entities": meta}, m=6
    )
    assert ok["k_fitted"] == 4
    with pytest.raises(ValueError, match="k_fitted=4 in L8 metadata != len\\(freeze k_values\\)=5"):
        derive_candidate_counts(
            {"k_values": [2, 4, 6, 8, 10], "hooks": [0, 4, 9, 11]}, {"structural": meta, "entities": meta}, m=6
        )


def test_p30_part6b_reader_k_values_mismatch_leaves_no_ledger(small_env):
    """Part 6b: the k_fitted check runs before the ledger, so a mismatch does not burn BH_READ."""
    runs_dir, freeze_path, _, gap_run_id = small_env
    _rewrite_freeze(freeze_path, k_values=[2, 4, 6, 8, 10])
    with pytest.raises(ValueError, match="k_fitted=4 in L8 metadata"):
        _call_bh(small_env)
    assert not (runs_dir / gap_run_id / "BH_READ").exists()


# ---- Part 7: S_K4 leaves the BH family --------------------------------------


def test_p30_part7_freeze_files_have_three_member_family():
    """Part 7: the three freeze templates/drafts carry bh_family [G_K2, G_K6, G_K8]; S_K4 is still an allowed label."""
    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "stage1"
    for name in ("FREEZE.template.yaml", "FREEZE.draft.yaml", "FREEZE.deduped.draft.yaml"):
        data = yaml.safe_load((cfg_dir / name).read_text(encoding="utf-8"))
        assert data["bh_family"] == ["G_K2", "G_K6", "G_K8"], name
        assert "S_K4" not in data["bh_family"], name
        assert data["bh_q"] == 0.05, name
    assert "S_K4" in ALLOWED_BH_LABELS


def test_p30_part7_m_is_six_and_s_k4_only_in_cross_check(small_env):
    """Part 7: default family gives m = 6 (2 behaviors x 3 labels); S_K4 is computed in cross_checks, not a member."""
    out = _call_bh(small_env)
    assert out["m"] == 6
    assert out["candidate_counts"]["bh_family_members_m"] == 6
    assert len(out["family_results"]) == 6
    assert {r["label"] for r in out["family_results"]} == {"G_K2", "G_K6", "G_K8"}
    for b in ("structural", "entities"):
        assert set(out["cross_checks"][b]["S_K4"]) == {"point", "ci_2_5", "ci_97_5"}


def test_p30_part7_freeze_may_still_include_s_k4(small_env):
    """Part 7: a freeze that lists S_K4 is still accepted (m = 8)."""
    _, freeze_path, _, _ = small_env
    _rewrite_freeze(freeze_path, bh_family=["G_K2", "G_K6", "G_K8", "S_K4"])
    out = _call_bh(small_env)
    assert out["m"] == 8
    assert {r["label"] for r in out["family_results"]} == {"G_K2", "G_K6", "G_K8", "S_K4"}
