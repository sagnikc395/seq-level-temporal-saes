"""Unit and gate tests for control_report.py (spec v2, Prompt 24).

Gates tested:
- C1 & C2: Identical cluster draws and contrast formulas across calls.
- C3: Synthetic RecordBatches through sweeps + score_test + control_report:
      (a) Persistent signal: |S| < 0.02 and D_L8 > 0 (AUROC ~ 0.8).
      (b) Ordered signal: S > 0.03.
- C4: Must-fail cases: missing/in-progress ledger, existing control.json, leak scan,
      meta.run_id mismatch, bad record_keys, gap.json different freeze_id, B < MIN_B.
- O1: Order priority: ceiling flag alone with point >= 0.03 gives 'uninformative', not 'downgrade'.
- O2: Exact boundary conditions (threshold_g, threshold_s, ceiling, floor).
- O3: Fail-closed checks (missing flags, missing ceiling, NaN point/ci/S, missing h1_status,
      missing behavior in gap_json, near-miss freeze_id, control B < MIN_B, disagreeing flags).
- O4: Wiring end-to-end: D8_minus_D0.point == D_L8.point - D_L0.point, CI differs.
- O5: Sentence wording: downgrade of non-winning behavior does not downgrade winner;
      both winning null -> finalized; no gap winner -> no finalized.
- O6: Determinism: byte-identical control.json except git_head and timestamps.
- O7: One-shot: second call raises FileExistsError; crash after ledger write still leaves
      ledger and next call raises.
- O8: Pair clusters: cluster_unit == "pair", n_test_clusters == n_pairs, pair label checks,
      direct gap comparison confirms pair clustering used.
- O9: Provenance: missing dataset file raises; freeze sha mismatch raises; record_key tests.
- O10: No leak scanner passes on full fixture output.
- D4: select_best_single computed from select metadata only (test AUROC ignored).
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from stsae.measure import gap
from stsae.measure.control_report import (
    final_status,
    main as control_report_main,
    run_persistence_control_report,
    validate_no_leak_or_verdict_strings,
)
from stsae.measure.extract import compute_file_sha256
from stsae.measure.features import RecordBatch
from stsae.measure.probes import run_probe_sweep, score_test


def make_valid_test_freeze(
    freeze_file: Path,
    freeze_id: str,
    bootstrap_B: int = 10000,
    bootstrap_seed: int = 20261111,
    persistence_sha: str | None = None,
) -> Path:
    """Create a minimal valid FREEZE YAML file for testing."""
    freeze_data: dict[str, Any] = {
        "freeze_id": freeze_id,
        "bootstrap_B": bootstrap_B,
        "bootstrap_seed": bootstrap_seed,
    }
    if persistence_sha is not None:
        freeze_data["expected_dataset_sha256"] = {"persistence": persistence_sha}
    with open(freeze_file, "w", encoding="utf-8") as f:
        yaml.dump(freeze_data, f)
    return freeze_file


def make_gap_run(runs_dir: Path, freeze_id: str, seed: int = 42, B: int = 10000) -> str:
    """Write a minimal valid gap.json under runs/gap_<freeze_id>/ and return its gap_run_id.

    Prompt 30 Part 3: run_persistence_control_report requires gap_run_id, so every happy-path or
    late-failure call needs a gap.json whose run_ids, seed and B match the freeze.
    """
    gap_run_id = f"gap_{freeze_id}"
    gap_dir = runs_dir / gap_run_id
    gap_dir.mkdir(parents=True, exist_ok=True)
    gap_data = {
        "seed": seed,
        "B": B,
        "behaviors": {
            "structural": {"run_id": f"s1-structural-{freeze_id}", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": f"s1-entities-{freeze_id}", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }
    with open(gap_dir / "gap.json", "w", encoding="utf-8") as f:
        json.dump(gap_data, f)
    return gap_run_id


def make_synthetic_persistence_records(
    N: int = 4000,
    W: int = 256,
    D: int = 16,
    signal_type: str = "persistent",
    seed: int = 42,
) -> tuple[RecordBatch, RecordBatch]:
    """Generate pair of L8 and L0 RecordBatches with persistence layout."""
    rng = np.random.RandomState(seed)
    n_fit = int(N * 0.5)
    n_sel = int(N * 0.25)
    n_test = N - n_fit - n_sel
    splits = ["fit"] * n_fit + ["select"] * n_sel + ["test"] * n_test
    clusters = [f"doc_{i}" for i in range(N)]
    pairs = [f"pair_{i // 2 + 1}" for i in range(N)]
    t = np.full(N, 100, dtype=np.int32)
    y = np.array([i % 2 for i in range(N)], dtype=np.int32)
    record_keys = [f"persistence_v3:{i // 2 + 1}:{y[i]}" for i in range(N)]

    w = rng.randn(D).astype(np.float32)
    w /= np.linalg.norm(w)

    acts_l8 = np.zeros((N, W, D), dtype=np.float32)
    acts_l0 = rng.randn(N, W, D).astype(np.float32)

    if signal_type == "persistent":
        # H[i, p] = y_i * w + noise at every p (single AUROC ~ 0.8)
        signal_scale = 1.15
        for i in range(N):
            acts_l8[i] = y[i] * w * signal_scale + rng.randn(W, D) * 1.0
    elif signal_type == "ordered":
        # Signal depends on temporal difference H[t] - H[t-1]
        acts_l8 = rng.randn(N, W, D).astype(np.float32) * 1.0
        for i in range(N):
            acts_l8[i, 100] += y[i] * w * 1.5
            acts_l8[i, 99] -= y[i] * w * 1.5
    else:
        raise ValueError(f"Unknown signal_type '{signal_type}'")

    b_l8 = RecordBatch(
        H=acts_l8,
        t=t,
        y=y,
        split=splits,
        cluster=clusters,
        pair=pairs,
        record_key=record_keys,
    )
    b_l0 = RecordBatch(
        H=acts_l0,
        t=t,
        y=y,
        split=splits,
        cluster=clusters,
        pair=pairs,
        record_key=record_keys,
    )
    return b_l8, b_l0


# ============================================================================
# Gate C1 & C2: Identical cluster draws and contrast formulas
# ============================================================================


def test_gate_c1_and_c2_two_calls_and_contrast_identity(tmp_path: Path):
    """Gates C1 and C2:
    C1: D_L8 point and CI identical across the two calls; persistence-call primary_gap_G equals D_L8.
    C2: entities-call primary_gap_G.point_estimate == D_L8.point - D_L0.point exactly;
        its CI comes only from that call, never combined from D_L8 and D_L0 CIs.
    """
    b_l8, b_l0 = make_synthetic_persistence_records(signal_type="persistent", seed=42)
    sw_l8 = run_probe_sweep(b_l8, seed=42, tau_max=3, k_values=(4,), include_samedoc=True)
    sw_l0 = run_probe_sweep(b_l0, seed=42, tau_max=3, k_values=(4,), include_samedoc=False)

    runs_dir = tmp_path / "runs"
    run_id = "s1-persistence-c1c2"
    score_test(run_id, {"L8": sw_l8, "L0": sw_l0}, _test_only_runs_dir_override=runs_dir)

    meta_path = runs_dir / run_id / "test_metadata.json"
    with open(meta_path) as f:
        meta = json.load(f)

    y = np.asarray(meta["y"], dtype=np.int64)
    clusters = np.asarray(meta["pair"], dtype=object)  # Part B: pair clusters
    scores_dict = meta["scores"]
    t_star_L8 = int(meta["tau_star"]["L8"])
    t_star_L0 = int(meta["tau_star"]["L0"])
    conf_meta = meta["confirmatory"]
    ptype_meta = meta["probe_type"]
    select_aurocs = meta["select_aurocs"]["L8"]
    select_best_single = max(float(select_aurocs[f"single_tau_{tau}"]) for tau in range(4))
    conv_meta = meta["converged"]
    edge_meta = meta["c_at_edge"]

    # Call 1: behavior="persistence"
    res_pers = gap.bootstrap_gap_single_behavior(
        y=y,
        clusters=clusters,
        scores_L8=scores_dict["L8"],
        scores_L0=scores_dict["L0"],
        tau_star_L8=t_star_L8,
        tau_star_L0=t_star_L0,
        behavior="persistence",
        B=10000,
        seed=42,
        confirmatory_flags=conf_meta,
        probe_types=ptype_meta,
        select_best_single=select_best_single,
        converged_flags=conv_meta,
        c_at_edge_flags=edge_meta,
    )

    # Call 2: behavior="entities"
    res_ent = gap.bootstrap_gap_single_behavior(
        y=y,
        clusters=clusters,
        scores_L8=scores_dict["L8"],
        scores_L0=scores_dict["L0"],
        tau_star_L8=t_star_L8,
        tau_star_L0=t_star_L0,
        behavior="entities",
        B=10000,
        seed=42,
        confirmatory_flags=conf_meta,
        probe_types=ptype_meta,
        select_best_single=select_best_single,
        converged_flags=conv_meta,
        c_at_edge_flags=edge_meta,
    )

    # C1: D_L8 point and CI identical across both calls
    assert res_pers["D_L8"]["point_estimate"] == res_ent["D_L8"]["point_estimate"]
    assert res_pers["D_L8"]["ci_2_5"] == res_ent["D_L8"]["ci_2_5"]
    assert res_pers["D_L8"]["ci_97_5"] == res_ent["D_L8"]["ci_97_5"]

    # C1: persistence-call primary_gap_G equals D_L8
    assert res_pers["primary_gap_G"]["point_estimate"] == res_pers["D_L8"]["point_estimate"]
    assert res_pers["primary_gap_G"]["ci_2_5"] == res_pers["D_L8"]["ci_2_5"]
    assert res_pers["primary_gap_G"]["ci_97_5"] == res_pers["D_L8"]["ci_97_5"]

    # C2: entities-call primary_gap_G.point_estimate == D_L8.point - D_L0.point exactly
    diff_point = res_ent["D_L8"]["point_estimate"] - res_ent["D_L0"]["point_estimate"]
    assert abs(res_ent["primary_gap_G"]["point_estimate"] - diff_point) < 1e-12

    # C2: CI comes only from that call, never combined from D_L8 and D_L0 CIs
    naive_ci_2_5 = res_ent["D_L8"]["ci_2_5"] - res_ent["D_L0"]["ci_2_5"]
    naive_ci_97_5 = res_ent["D_L8"]["ci_97_5"] - res_ent["D_L0"]["ci_97_5"]
    assert res_ent["primary_gap_G"]["ci_2_5"] != naive_ci_2_5
    assert res_ent["primary_gap_G"]["ci_97_5"] != naive_ci_97_5


# ============================================================================
# Gate C3 & O4: Synthetic RecordBatches through sweep + score_test + control_report
# ============================================================================


def test_gate_c3_synthetic_record_batches_persistent_and_ordered(tmp_path: Path):
    """Gate C3 & O4:
    (a) Persistent signal: |S| < 0.02 and D_L8 > 0 with single AUROC ~ 0.8.
    (b) Ordered signal: S > 0.03.
    O4: End-to-end wiring check (D8_minus_D0.point == D_L8.point - D_L0.point and CI differs).
    """
    runs_dir = tmp_path / "runs"

    # Part (a): Persistent signal
    b_l8_a, b_l0_a = make_synthetic_persistence_records(signal_type="persistent", seed=42)
    sw_l8_a = run_probe_sweep(b_l8_a, seed=42, tau_max=3, k_values=(4,), include_samedoc=True)
    sw_l0_a = run_probe_sweep(b_l0_a, seed=42, tau_max=3, k_values=(4,), include_samedoc=False)

    run_id_a = "s1-persistence-pers01"
    score_test(run_id_a, {"L8": sw_l8_a, "L0": sw_l0_a}, _test_only_runs_dir_override=runs_dir)

    freeze_a = make_valid_test_freeze(tmp_path / "freeze_a.yaml", "pers01", bootstrap_B=10000, bootstrap_seed=42)

    ctrl_a = run_persistence_control_report(
        run_id=run_id_a,
        out_run_id="out_a",
        freeze_path=freeze_a,
        runs_dir=runs_dir,
        gap_run_id=make_gap_run(runs_dir, "pers01", seed=42),
    )

    # Assert AUROC ~ 0.8
    assert 0.70 <= ctrl_a["select_best_single"] <= 0.90
    # Assert |S| < 0.02
    assert abs(ctrl_a["S"]["point"]) < 0.02
    # Assert D_L8 > 0
    assert ctrl_a["D_L8"]["point"] > 0

    # Gate O4: Wiring end-to-end check
    diff_pt = ctrl_a["D_L8"]["point"] - ctrl_a["D_L0"]["point"]
    assert abs(ctrl_a["D8_minus_D0"]["point"] - diff_pt) < 1e-12
    assert ctrl_a["D8_minus_D0"]["ci_2_5"] != ctrl_a["D_L8"]["ci_2_5"]
    assert ctrl_a["D8_minus_D0"]["ci_97_5"] != ctrl_a["D_L8"]["ci_97_5"]

    # Part (b): Ordered signal
    b_l8_b, b_l0_b = make_synthetic_persistence_records(signal_type="ordered", seed=42)
    sw_l8_b = run_probe_sweep(b_l8_b, seed=42, tau_max=3, k_values=(4,), include_samedoc=True)
    sw_l0_b = run_probe_sweep(b_l0_b, seed=42, tau_max=3, k_values=(4,), include_samedoc=False)

    run_id_b = "s1-persistence-ord01"
    score_test(run_id_b, {"L8": sw_l8_b, "L0": sw_l0_b}, _test_only_runs_dir_override=runs_dir)

    freeze_b = make_valid_test_freeze(tmp_path / "freeze_b.yaml", "ord01", bootstrap_B=10000, bootstrap_seed=42)

    ctrl_b = run_persistence_control_report(
        run_id=run_id_b,
        out_run_id="out_b",
        freeze_path=freeze_b,
        runs_dir=runs_dir,
        gap_run_id=make_gap_run(runs_dir, "ord01", seed=42),
    )

    # Assert S > 0.03
    assert ctrl_b["S"]["point"] > 0.03


# ============================================================================
# Gate C4: Must-fail cases
# ============================================================================


def test_gate_c4_must_fail_cases(tmp_path: Path):
    """Gate C4 must-fail:
    - missing or in-progress ledger
    - existing control.json
    - recursive scan finds raw_p/holm_p/passed or PASS/FAIL
    - meta.run_id mismatch
    - a structural run passed as --run-id
    - gap.json with a different freeze_id
    - B < MIN_B
    """
    runs_dir = tmp_path / "runs"
    b_l8, b_l0 = make_synthetic_persistence_records(seed=42)
    sw_l8 = run_probe_sweep(b_l8, seed=42, tau_max=3, k_values=(4,), include_samedoc=True)
    sw_l0 = run_probe_sweep(b_l0, seed=42, tau_max=3, k_values=(4,), include_samedoc=False)

    run_id = "s1-persistence-f01"
    score_test(run_id, {"L8": sw_l8, "L0": sw_l0}, _test_only_runs_dir_override=runs_dir)

    # 1. B < MIN_B raises ValueError
    bad_b_freeze = make_valid_test_freeze(tmp_path / "bad_b_freeze.yaml", "f01", bootstrap_B=5000)
    with pytest.raises(ValueError, match="below minimum allowed MIN_B"):
        run_persistence_control_report(run_id, "out_1", freeze_path=bad_b_freeze, runs_dir=runs_dir, gap_run_id=make_gap_run(runs_dir, "f01", seed=20261111))

    valid_freeze = make_valid_test_freeze(tmp_path / "valid_freeze.yaml", "f01", bootstrap_B=10000)

    # 2. Missing TEST_READ ledger raises ValueError
    run_dir = runs_dir / run_id
    ledger = run_dir / "TEST_READ"
    ledger_backup = ledger.read_text()
    ledger.unlink()
    with pytest.raises(ValueError, match="TEST_READ ledger missing"):
        run_persistence_control_report(run_id, "out_2", freeze_path=valid_freeze, runs_dir=runs_dir, gap_run_id=make_gap_run(runs_dir, "f01", seed=20261111))

    # 3. In-progress TEST_READ ledger raises ValueError
    ledger.write_text("TEST_READ started\n")
    with pytest.raises(ValueError, match="TEST_READ ledger missing or incomplete"):
        run_persistence_control_report(run_id, "out_3", freeze_path=valid_freeze, runs_dir=runs_dir, gap_run_id=make_gap_run(runs_dir, "f01", seed=20261111))
    ledger.write_text(ledger_backup)

    # 4. Existing control.json raises FileExistsError
    out_dir = runs_dir / "out_existing"
    out_dir.mkdir(parents=True)
    (out_dir / "control.json").write_text("{}")
    with pytest.raises(FileExistsError, match="already exists"):
        run_persistence_control_report(run_id, "out_existing", freeze_path=valid_freeze, runs_dir=runs_dir, gap_run_id=make_gap_run(runs_dir, "f01", seed=20261111))

    # 5. meta.run_id mismatch raises ValueError
    meta_file = run_dir / "test_metadata.json"
    meta_orig = meta_file.read_text()
    meta_dict = json.loads(meta_orig)
    meta_dict["run_id"] = "s1-persistence-different"
    meta_file.write_text(json.dumps(meta_dict))
    with pytest.raises(ValueError, match="Metadata run_id mismatch"):
        run_persistence_control_report(run_id, "out_mismatch", freeze_path=valid_freeze, runs_dir=runs_dir, gap_run_id=make_gap_run(runs_dir, "f01", seed=20261111))
    meta_file.write_text(meta_orig)

    # 6. Structural run passed as run-id raises ValueError
    with pytest.raises(ValueError, match="does not match freeze_id"):
        run_persistence_control_report("s1-structural-f01", "out_struct", freeze_path=valid_freeze, runs_dir=runs_dir, gap_run_id=make_gap_run(runs_dir, "f01", seed=20261111))

    # 6b. Record keys not starting with persistence_v3: raises ValueError
    meta_dict_bad_keys = json.loads(meta_orig)
    meta_dict_bad_keys["record_key"] = {
        "L8": ["structural_1_0"] * len(meta_dict_bad_keys["y"]),
        "L0": ["structural_1_0"] * len(meta_dict_bad_keys["y"]),
    }
    meta_file.write_text(json.dumps(meta_dict_bad_keys))
    with pytest.raises(ValueError, match="does not match"):
        run_persistence_control_report(run_id, "out_bad_keys", freeze_path=valid_freeze, runs_dir=runs_dir, gap_run_id=make_gap_run(runs_dir, "f01", seed=20261111))
    meta_file.write_text(meta_orig)

    # 7. gap.json with a different freeze_id raises ValueError
    ctrl_data = {
        "run_id": "s1-persistence-frozen01",
        "B": 10000,
        "seed": 42,
        "select_best_single": 0.80,
        "flags": {"floor": False, "ceiling": False},
        "D_L8": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.015},
        "D8_minus_D0": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.015},
        "S": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.015},
    }
    gap_different_freeze = {
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-frozen02", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-frozen02", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }
    with pytest.raises(ValueError, match="does not match expected 's1-structural-frozen01'"):
        final_status(gap_different_freeze, ctrl_data)

    # 8. Recursive scan finds leak raises ValueError
    with pytest.raises(ValueError, match="Forbidden key 'raw_p'"):
        validate_no_leak_or_verdict_strings({"raw_p": 0.05})
    with pytest.raises(ValueError, match="Forbidden key 'holm_p'"):
        validate_no_leak_or_verdict_strings({"holm_p": 0.05})
    with pytest.raises(ValueError, match="Forbidden key 'passed'"):
        validate_no_leak_or_verdict_strings({"nested": {"passed": True}})
    with pytest.raises(ValueError, match="Forbidden substring 'PASS'"):
        validate_no_leak_or_verdict_strings({"verdict": "PASS"})
    with pytest.raises(ValueError, match="Forbidden substring 'FAIL'"):
        validate_no_leak_or_verdict_strings(["test", "FAILED"])


# ============================================================================
# Gate O1: Order Priority (ceiling alone with point >= 0.03 -> uninformative)
# ============================================================================


def test_gate_o1_order_priority():
    """Gate O1: ceiling flag alone with point >= 0.03 gives 'uninformative', not 'downgrade'."""
    gap_json = {
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-f01", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-f01", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }

    # select_best_single >= 0.97 triggers ceiling
    ctrl = {
        "run_id": "s1-persistence-f01",
        "B": 10000,
        "seed": 42,
        "select_best_single": 0.98,
        "flags": {"floor": False, "ceiling": True},
        "D_L8": {"point": 0.05, "ci_2_5": 0.02, "ci_97_5": 0.08},  # point >= 0.03
        "D8_minus_D0": {"point": 0.05, "ci_2_5": 0.02, "ci_97_5": 0.08},
        "S": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
    }

    res = final_status(gap_json, ctrl)
    # Order must give uninformative first
    assert res["per_behavior"]["structural"]["status"] == "uninformative"
    assert res["per_behavior"]["entities"]["status"] == "uninformative"


# ============================================================================
# Gate O2: Exact Boundary Conditions
# ============================================================================


def test_gate_o2_boundaries():
    """Gate O2:
    point = 0.03 -> downgrade; point 0.0299, ci_97_5 = 0.03 -> provisional;
    ci_97_5 = 0.0299 -> null; S ci_97_5 = cfg.threshold_s exactly -> blocked;
    select = 0.97 -> ceiling; select = 0.65 -> not floor; select = 0.6499 -> floor.
    """
    cfg = gap.VerdictConfig()
    gap_json = {
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-f01", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-f01", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }

    base = {
        "run_id": "s1-persistence-f01",
        "B": 10000,
        "seed": 42,
        "select_best_single": 0.80,
        "flags": {"floor": False, "ceiling": False},
        "D_L8": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
        "D8_minus_D0": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
        "S": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
    }

    # 1. point = 0.03 -> downgrade
    c1 = copy.deepcopy(base)
    c1["D_L8"] = {"point": 0.03, "ci_2_5": 0.01, "ci_97_5": 0.05}
    assert final_status(gap_json, c1, cfg=cfg)["per_behavior"]["structural"]["status"] == "downgrade"

    # 2. point = 0.0299, ci_97_5 = 0.03 -> provisional
    c2 = copy.deepcopy(base)
    c2["D_L8"] = {"point": 0.0299, "ci_2_5": 0.01, "ci_97_5": 0.03}
    assert final_status(gap_json, c2, cfg=cfg)["per_behavior"]["structural"]["status"] == "provisional"

    # 3. ci_97_5 = 0.0299 -> null
    c3 = copy.deepcopy(base)
    c3["D_L8"] = {"point": 0.0299, "ci_2_5": 0.01, "ci_97_5": 0.0299}
    assert final_status(gap_json, c3, cfg=cfg)["per_behavior"]["structural"]["status"] == "null"

    # 4. S ci_97_5 = cfg.threshold_s exactly -> order_claims_blocked = True
    c4 = copy.deepcopy(base)
    c4["S"] = {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": cfg.threshold_s}
    assert final_status(gap_json, c4, cfg=cfg)["order_claims_blocked"] is True

    # 5. select = 0.97 -> ceiling True
    c5 = copy.deepcopy(base)
    c5["select_best_single"] = 0.97
    c5["flags"] = {"floor": False, "ceiling": True}
    assert final_status(gap_json, c5, cfg=cfg)["per_behavior"]["structural"]["status"] == "uninformative"

    # 6. select = 0.65 -> floor False
    c6 = copy.deepcopy(base)
    c6["select_best_single"] = 0.65
    c6["flags"] = {"floor": False, "ceiling": False}
    assert final_status(gap_json, c6, cfg=cfg)["per_behavior"]["structural"]["status"] == "null"

    # 7. select = 0.6499 -> floor True
    c7 = copy.deepcopy(base)
    c7["select_best_single"] = 0.6499
    c7["flags"] = {"floor": True, "ceiling": False}
    assert final_status(gap_json, c7, cfg=cfg)["per_behavior"]["structural"]["status"] == "uninformative"


# ============================================================================
# Gate O3: Fail-Closed Assertions
# ============================================================================


def test_gate_o3_fail_closed():
    """Gate O3:
    missing flags dict; flags without ceiling; NaN point; NaN ci; NaN S;
    missing h1_status; missing behavior in gap_json; near-miss freeze id;
    control B < MIN_B; stored flags disagreeing with select_best_single.
    Each must raise ValueError.
    """
    valid_gap = {
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-v1", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-v1", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }

    base_ctrl = {
        "run_id": "s1-persistence-v1",
        "B": 10000,
        "seed": 42,
        "select_best_single": 0.80,
        "flags": {"floor": False, "ceiling": False},
        "D_L8": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
        "D8_minus_D0": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
        "S": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
    }

    # 1. missing flags dict
    c = copy.deepcopy(base_ctrl)
    del c["flags"]
    with pytest.raises(ValueError, match="control_json\\['flags'\\] must be a dictionary"):
        final_status(valid_gap, c)

    # 2. flags without ceiling
    c = copy.deepcopy(base_ctrl)
    del c["flags"]["ceiling"]
    with pytest.raises(ValueError, match="ceiling.*must be a boolean"):
        final_status(valid_gap, c)

    # 3. NaN point
    c = copy.deepcopy(base_ctrl)
    c["D_L8"]["point"] = float("nan")
    with pytest.raises(ValueError, match="must be a finite float"):
        final_status(valid_gap, c)

    # 4. NaN ci
    c = copy.deepcopy(base_ctrl)
    c["D_L8"]["ci_97_5"] = float("inf")
    with pytest.raises(ValueError, match="must be a finite float"):
        final_status(valid_gap, c)

    # 5. NaN S
    c = copy.deepcopy(base_ctrl)
    c["S"]["point"] = float("nan")
    with pytest.raises(ValueError, match="must be a finite float"):
        final_status(valid_gap, c)

    # 6. missing h1_status
    g = copy.deepcopy(valid_gap)
    del g["verdict"]
    with pytest.raises(ValueError, match="missing required 'h1_status'"):
        final_status(g, base_ctrl)

    # 7. missing behavior in gap_json (e.g. entities missing)
    g = copy.deepcopy(valid_gap)
    del g["behaviors"]["entities"]
    with pytest.raises(ValueError, match="missing required behavior 'entities'"):
        final_status(g, base_ctrl)

    # 8. near-miss freeze id (s1-structural-xv1 vs freeze v1)
    g = copy.deepcopy(valid_gap)
    g["behaviors"]["structural"]["run_id"] = "s1-structural-xv1"
    with pytest.raises(ValueError, match="does not match expected 's1-structural-v1'"):
        final_status(g, base_ctrl)

    # 9. control B < MIN_B
    c = copy.deepcopy(base_ctrl)
    c["B"] = 5000
    with pytest.raises(ValueError, match="less than MIN_B"):
        final_status(valid_gap, c)

    # 10. stored flags disagreeing with select_best_single
    c = copy.deepcopy(base_ctrl)
    c["select_best_single"] = 0.98  # should be ceiling=True
    c["flags"]["ceiling"] = False  # stored disagrees
    with pytest.raises(ValueError, match="Stored ceiling flag.*disagrees"):
        final_status(valid_gap, c)


# ============================================================================
# Gate O5: Sentence Wording & Per-Behavior win_kept
# ============================================================================


def test_gate_o5_sentence():
    """Gate O5:
    - structural status 'downgrade' with entities-only gap win leaves entities win_kept True
      and sentence finalized.
    - both behaviors winning with both null -> finalized wording.
    - no gap winner -> no finalized wording.
    """
    base_ctrl = {
        "run_id": "s1-persistence-v1",
        "B": 10000,
        "seed": 42,
        "select_best_single": 0.80,
        "flags": {"floor": False, "ceiling": False},
        "D_L8": {"point": 0.04, "ci_2_5": 0.02, "ci_97_5": 0.06},  # structural -> downgrade
        "D8_minus_D0": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},  # entities -> null
        "S": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
    }

    # Case 1: structural downgrade with entities-only gap win
    gap1 = {
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-v1", "primary_gap_G": {"passed": False}},
            "entities": {"run_id": "s1-entities-v1", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }
    res1 = final_status(gap1, base_ctrl)
    assert res1["per_behavior"]["structural"]["win_kept"] is False
    assert res1["per_behavior"]["entities"]["win_kept"] is True
    assert "Persistence control is null; confirmatory verdict is finalized." in res1["sentence"]

    # Case 2: both behaviors winning with both null
    ctrl_both_null = copy.deepcopy(base_ctrl)
    ctrl_both_null["D_L8"] = {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02}  # structural -> null
    gap2 = {
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-v1", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-v1", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }
    res2 = final_status(gap2, ctrl_both_null)
    assert res2["per_behavior"]["structural"]["win_kept"] is True
    assert res2["per_behavior"]["entities"]["win_kept"] is True
    assert "Persistence control is null; confirmatory verdict is finalized." in res2["sentence"]

    # Case 3: no gap winner -> no finalized wording
    gap3 = {
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-v1", "primary_gap_G": {"passed": False}},
            "entities": {"run_id": "s1-entities-v1", "primary_gap_G": {"passed": False}},
        },
        "verdict": {"h1_status": "inconclusive"},
    }
    res3 = final_status(gap3, ctrl_both_null)
    assert "finalized" not in res3["sentence"]
    assert "No confirmatory behavior won in gap analysis" in res3["sentence"]


# ============================================================================
# Gate O6: Determinism
# ============================================================================


def test_gate_o6_determinism(tmp_path: Path):
    """Gate O6: same inputs and freeze give byte-identical control.json except git_head and timestamps."""
    runs_dir = tmp_path / "runs"
    b_l8, b_l0 = make_synthetic_persistence_records(seed=42)
    sw_l8 = run_probe_sweep(b_l8, seed=42, tau_max=3, k_values=(4,), include_samedoc=True)
    sw_l0 = run_probe_sweep(b_l0, seed=42, tau_max=3, k_values=(4,), include_samedoc=False)

    run_id = "s1-persistence-det01"
    score_test(run_id, {"L8": sw_l8, "L0": sw_l0}, _test_only_runs_dir_override=runs_dir)

    freeze_file = make_valid_test_freeze(tmp_path / "freeze_det.yaml", "det01", bootstrap_B=10000, bootstrap_seed=42)

    ctrl1 = run_persistence_control_report(
        run_id=run_id,
        out_run_id="out_det1",
        freeze_path=freeze_file,
        runs_dir=runs_dir,
        gap_run_id=make_gap_run(runs_dir, "det01", seed=42),
    )

    # Remove CONTROL_READ ledger to simulate identical repeated run under new out_run_id
    (runs_dir / run_id / "CONTROL_READ").unlink()

    ctrl2 = run_persistence_control_report(
        run_id=run_id,
        out_run_id="out_det2",
        freeze_path=freeze_file,
        runs_dir=runs_dir,
        gap_run_id=make_gap_run(runs_dir, "det01", seed=42),
    )

    # Exclude out_run_id, git_head, time-varying fields
    d1 = copy.deepcopy(ctrl1)
    d2 = copy.deepcopy(ctrl2)
    d1["out_run_id"] = "normalized"
    d2["out_run_id"] = "normalized"
    d1["git_head"] = "normalized"
    d2["git_head"] = "normalized"

    json1 = json.dumps(d1, sort_keys=True, indent=2)
    json2 = json.dumps(d2, sort_keys=True, indent=2)
    assert json1 == json2


# ============================================================================
# Gate O7: One-Shot Execution and Ledger (Prompt 25 Part A)
# ============================================================================


def test_gate_o7_one_shot_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Gate O7 (Prompt 25 Part A):
    - bad gap_run_id -> raises and NO CONTROL_READ exists afterwards;
    - gap.json present but run-id mismatch -> raises, no ledger;
    - gap.json missing passed -> raises, no ledger;
    - two writers racing -> FileExistsError;
    - a second call for the same persistence run id (same out_run_id AND different out_run_id) raises;
    - a crash after the ledger write still leaves the ledger with status='crashed' and the next call raises.
    """
    runs_dir = tmp_path / "runs"
    b_l8, b_l0 = make_synthetic_persistence_records(seed=42)
    sw_l8 = run_probe_sweep(b_l8, seed=42, tau_max=3, k_values=(4,), include_samedoc=True)
    sw_l0 = run_probe_sweep(b_l0, seed=42, tau_max=3, k_values=(4,), include_samedoc=False)

    run_id = "s1-persistence-oneshot01"
    score_test(run_id, {"L8": sw_l8, "L0": sw_l0}, _test_only_runs_dir_override=runs_dir)

    freeze_file = make_valid_test_freeze(tmp_path / "freeze_os.yaml", "oneshot01", bootstrap_B=10000, bootstrap_seed=42)

    # A1.1: Bad gap_run_id -> raises FileNotFoundError and NO CONTROL_READ exists afterwards
    with pytest.raises(FileNotFoundError, match="gap.json not found"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_bad_gap",
            gap_run_id="nonexistent_gap_run",
            freeze_path=freeze_file,
            runs_dir=runs_dir,
        )
    assert not (runs_dir / run_id / "CONTROL_READ").exists()

    # A1.2: gap.json present but run-id mismatch -> raises ValueError and NO CONTROL_READ exists
    bad_gap_dir = runs_dir / "gap_mismatch"
    bad_gap_dir.mkdir(parents=True)
    bad_gap_data = {
        "seed": 42,
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-wrongfreeze", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-oneshot01", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }
    with open(bad_gap_dir / "gap.json", "w") as f:
        json.dump(bad_gap_data, f)

    with pytest.raises(ValueError, match="does not match expected 's1-structural-oneshot01'"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_mismatch_gap",
            gap_run_id="gap_mismatch",
            freeze_path=freeze_file,
            runs_dir=runs_dir,
        )
    assert not (runs_dir / run_id / "CONTROL_READ").exists()

    # A1.3: gap.json missing passed -> raises ValueError and NO CONTROL_READ exists
    bad_gap2_dir = runs_dir / "gap_missing_passed"
    bad_gap2_dir.mkdir(parents=True)
    bad_gap2_data = {
        "seed": 42,
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-oneshot01", "primary_gap_G": {}},  # missing passed
            "entities": {"run_id": "s1-entities-oneshot01", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }
    with open(bad_gap2_dir / "gap.json", "w") as f:
        json.dump(bad_gap2_data, f)

    with pytest.raises(ValueError, match="missing boolean 'passed'"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_missing_passed",
            gap_run_id="gap_missing_passed",
            freeze_path=freeze_file,
            runs_dir=runs_dir,
        )
    assert not (runs_dir / run_id / "CONTROL_READ").exists()

    # Prompt 28 Part A: gap.json seed mismatch -> raises ValueError and NO CONTROL_READ exists
    bad_gap_seed_dir = runs_dir / "gap_bad_seed"
    bad_gap_seed_dir.mkdir(parents=True)
    bad_gap_seed_data = {
        "seed": 9999,
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-oneshot01", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-oneshot01", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }
    with open(bad_gap_seed_dir / "gap.json", "w") as f:
        json.dump(bad_gap_seed_data, f)

    with pytest.raises(ValueError, match="gap.json seed=9999 != freeze bootstrap_seed=42"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_bad_seed_gap",
            gap_run_id="gap_bad_seed",
            freeze_path=freeze_file,
            runs_dir=runs_dir,
        )
    assert not (runs_dir / run_id / "CONTROL_READ").exists()

    # Prompt 28 Part A: gap.json B mismatch -> raises ValueError and NO CONTROL_READ exists
    bad_gap_b_dir = runs_dir / "gap_bad_b"
    bad_gap_b_dir.mkdir(parents=True)
    bad_gap_b_data = {
        "seed": 42,
        "B": 20000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-oneshot01", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-oneshot01", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }
    with open(bad_gap_b_dir / "gap.json", "w") as f:
        json.dump(bad_gap_b_data, f)

    with pytest.raises(ValueError, match="gap.json B=20000 != freeze bootstrap_B=10000"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_bad_b_gap",
            gap_run_id="gap_bad_b",
            freeze_path=freeze_file,
            runs_dir=runs_dir,
        )
    assert not (runs_dir / run_id / "CONTROL_READ").exists()

    # A2: First call succeeds and writes CONTROL_READ exclusively
    run_persistence_control_report(
        run_id=run_id,
        out_run_id="out_os1",
        freeze_path=freeze_file,
        runs_dir=runs_dir,
        gap_run_id=make_gap_run(runs_dir, "oneshot01", seed=42),
    )
    assert (runs_dir / run_id / "CONTROL_READ").exists()
    ledger_content = json.loads((runs_dir / run_id / "CONTROL_READ").read_text())
    assert ledger_content["status"] == "completed"

    # Second call with same out_run_id raises FileExistsError (on control.json or CONTROL_READ)
    with pytest.raises(FileExistsError):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_os1",
            freeze_path=freeze_file,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "oneshot01", seed=42),
        )

    # Second call with different out_run_id raises FileExistsError on CONTROL_READ
    with pytest.raises(FileExistsError, match="CONTROL_READ already exists"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_os2",
            freeze_path=freeze_file,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "oneshot01", seed=42),
        )

    # A2 Racing writers test: simulated concurrent open raising FileExistsError
    run_id_race = "s1-persistence-race01"
    score_test(run_id_race, {"L8": sw_l8, "L0": sw_l0}, _test_only_runs_dir_override=runs_dir)
    freeze_race = make_valid_test_freeze(tmp_path / "freeze_race.yaml", "race01", bootstrap_B=10000, bootstrap_seed=42)

    # Pre-create CONTROL_READ right before exclusive open to simulate race
    orig_open = open

    def race_open(path, *args, **kwargs):
        if str(path).endswith("CONTROL_READ") and "x" in args:
            # Simulate a concurrent writer having just created the file
            with orig_open(path, "w", encoding="utf-8") as f:
                json.dump({"out_run_id": "other_writer", "status": "in_progress"}, f)
        return orig_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", race_open)
    with pytest.raises(FileExistsError, match="CONTROL_READ already exists"):
        run_persistence_control_report(
            run_id=run_id_race,
            out_run_id="out_race",
            freeze_path=freeze_race,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "race01", seed=42),
        )
    monkeypatch.undo()

    # A3 Crash test: run where bootstrap fails after ledger write
    run_id_crash = "s1-persistence-crash01"
    score_test(run_id_crash, {"L8": sw_l8, "L0": sw_l0}, _test_only_runs_dir_override=runs_dir)
    freeze_crash = make_valid_test_freeze(tmp_path / "freeze_crash.yaml", "crash01", bootstrap_B=10000, bootstrap_seed=42)

    def failing_bootstrap(*args, **kwargs):
        raise RuntimeError("Simulated crash in bootstrap")

    monkeypatch.setattr(gap, "bootstrap_gap_single_behavior", failing_bootstrap)

    with pytest.raises(RuntimeError, match="Simulated crash"):
        run_persistence_control_report(
            run_id=run_id_crash,
            out_run_id="out_crash",
            freeze_path=freeze_crash,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "crash01", seed=42),
        )

    # Verify CONTROL_READ was written and updated to crashed
    crash_ledger = json.loads((runs_dir / run_id_crash / "CONTROL_READ").read_text())
    assert crash_ledger["status"] == "crashed"
    assert crash_ledger["exception"] == "RuntimeError"
    # Verify no partial control.json written
    assert not (runs_dir / "out_crash" / "control.json").exists()

    # Re-running after crash raises FileExistsError stating previous attempt crashed
    monkeypatch.undo()
    with pytest.raises(FileExistsError, match="previous attempt crashed with RuntimeError"):
        run_persistence_control_report(
            run_id=run_id_crash,
            out_run_id="out_crash2",
            freeze_path=freeze_crash,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "crash01", seed=42),
        )


# ============================================================================
# Gate O8: Pair Clustering
# ============================================================================


def test_gate_o8_pair_clustering(tmp_path: Path):
    """Gate O8:
    - control.json cluster_unit == "pair", n_test_clusters == n_pairs.
    - pairs that are not exactly two records with labels {0, 1} raise.
    - direct gap comparison confirms pair clustering is used.
    """
    runs_dir = tmp_path / "runs"
    b_l8, b_l0 = make_synthetic_persistence_records(N=400, seed=42)
    sw_l8 = run_probe_sweep(b_l8, seed=42, tau_max=3, k_values=(4,), include_samedoc=True)
    sw_l0 = run_probe_sweep(b_l0, seed=42, tau_max=3, k_values=(4,), include_samedoc=False)

    run_id = "s1-persistence-pair01"
    score_test(run_id, {"L8": sw_l8, "L0": sw_l0}, _test_only_runs_dir_override=runs_dir)
    freeze_file = make_valid_test_freeze(tmp_path / "freeze_pair.yaml", "pair01", bootstrap_B=10000, bootstrap_seed=42)

    ctrl = run_persistence_control_report(
        run_id=run_id,
        out_run_id="out_pair",
        freeze_path=freeze_file,
        runs_dir=runs_dir,
        gap_run_id=make_gap_run(runs_dir, "pair01", seed=42),
    )

    # 1. cluster_unit == "pair", n_test_clusters == n_pairs
    assert ctrl["cluster_unit"] == "pair"
    # N=400 total, 100 in test split -> 50 pairs
    assert ctrl["n_test_clusters"] == 50

    # 2. Corrupted pair: swap pairs between index 1 (y=1) and index 2 (y=0)
    # so pair_1 has labels {0} and pair_2 has labels {1} (counts remain exactly 2)
    run_dir = runs_dir / run_id
    meta_path = run_dir / "test_metadata.json"
    with open(meta_path) as f:
        meta_dict = json.load(f)

    meta_corrupted = copy.deepcopy(meta_dict)
    meta_corrupted["pair"][1], meta_corrupted["pair"][2] = (
        meta_corrupted["pair"][2],
        meta_corrupted["pair"][1],
    )
    meta_path.write_text(json.dumps(meta_corrupted))
    (run_dir / "CONTROL_READ").unlink()

    with pytest.raises(ValueError, match="does not have labels {0, 1}"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_pair_bad",
            freeze_path=freeze_file,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "pair01", seed=42),
        )

    meta_path.write_text(json.dumps(meta_dict))

    # 3. Direct gap comparison confirms pair clusters were used and match directly
    y_test = np.asarray(meta_dict["y"], dtype=np.int64)
    pair_clusters = np.asarray(meta_dict["pair"], dtype=object)
    doc_clusters = np.asarray(meta_dict["cluster"], dtype=object)

    t_star_L8 = int(meta_dict["tau_star"]["L8"])
    t_star_L0 = int(meta_dict["tau_star"]["L0"])
    select_best_single = max(float(meta_dict["select_aurocs"]["L8"][f"single_tau_{tau}"]) for tau in range(4))

    direct_pair = gap.bootstrap_gap_single_behavior(
        y=y_test,
        clusters=pair_clusters,
        scores_L8=meta_dict["scores"]["L8"],
        scores_L0=meta_dict["scores"]["L0"],
        tau_star_L8=t_star_L8,
        tau_star_L0=t_star_L0,
        behavior="persistence",
        B=10000,
        seed=42,
        confirmatory_flags=meta_dict["confirmatory"],
        probe_types=meta_dict["probe_type"],
        select_best_single=select_best_single,
        converged_flags=meta_dict["converged"],
        c_at_edge_flags=meta_dict["c_at_edge"],
    )

    direct_doc = gap.bootstrap_gap_single_behavior(
        y=y_test,
        clusters=doc_clusters,
        scores_L8=meta_dict["scores"]["L8"],
        scores_L0=meta_dict["scores"]["L0"],
        tau_star_L8=t_star_L8,
        tau_star_L0=t_star_L0,
        behavior="persistence",
        B=10000,
        seed=42,
        confirmatory_flags=meta_dict["confirmatory"],
        probe_types=meta_dict["probe_type"],
        select_best_single=select_best_single,
        converged_flags=meta_dict["converged"],
        c_at_edge_flags=meta_dict["c_at_edge"],
    )

    assert ctrl["D_L8"]["ci_2_5"] == direct_pair["D_L8"]["ci_2_5"]
    assert ctrl["D_L8"]["ci_97_5"] == direct_pair["D_L8"]["ci_97_5"]
    assert (direct_doc["D_L8"]["ci_2_5"] != direct_pair["D_L8"]["ci_2_5"] or
            direct_doc["D_L8"]["ci_97_5"] != direct_pair["D_L8"]["ci_97_5"])


# ============================================================================
# Gate O9: Provenance Checks
# ============================================================================


def test_gate_o9_provenance(tmp_path: Path):
    """Gate O9:
    - missing dataset file raises FileNotFoundError.
    - freeze with wrong expected sha raises ValueError.
    - record_key tests (wrong format, wrong suffix, duplicate, L0 missing).
    """
    runs_dir = tmp_path / "runs"
    b_l8, b_l0 = make_synthetic_persistence_records(seed=42)
    sw_l8 = run_probe_sweep(b_l8, seed=42, tau_max=3, k_values=(4,), include_samedoc=True)
    sw_l0 = run_probe_sweep(b_l0, seed=42, tau_max=3, k_values=(4,), include_samedoc=False)

    run_id = "s1-persistence-prov01"
    score_test(run_id, {"L8": sw_l8, "L0": sw_l0}, _test_only_runs_dir_override=runs_dir)

    # Freeze with wrong expected sha raises ValueError
    wrong_sha_freeze = make_valid_test_freeze(
        tmp_path / "freeze_wrong_sha.yaml",
        "prov01",
        bootstrap_B=10000,
        bootstrap_seed=42,
        persistence_sha="0000000000000000000000000000000000000000000000000000000000000000",
    )
    with pytest.raises(ValueError, match="Persistence dataset SHA256 mismatch"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_wrong_sha",
            freeze_path=wrong_sha_freeze,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "prov01", seed=42),
        )

    # Record key: L0 missing raises ValueError
    meta_path = runs_dir / run_id / "test_metadata.json"
    meta_orig = meta_path.read_text()
    meta_dict = json.loads(meta_orig)

    valid_freeze = make_valid_test_freeze(tmp_path / "freeze_valid.yaml", "prov01", bootstrap_B=10000, bootstrap_seed=42)

    # 2. Record key dict with L0 missing raises ValueError
    meta_bad_l0 = copy.deepcopy(meta_dict)
    meta_bad_l0["record_key"] = {"L8": meta_dict["record_key"]}
    meta_path.write_text(json.dumps(meta_bad_l0))
    with pytest.raises(ValueError, match="must contain both 'L8' and 'L0'"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_bad_l0",
            freeze_path=valid_freeze,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "prov01", seed=42),
        )

    # 3. Record key dict with L8 != L0 raises ValueError
    meta_bad_diff = copy.deepcopy(meta_dict)
    meta_bad_diff["record_key"] = {
        "L8": meta_dict["record_key"],
        "L0": list(reversed(meta_dict["record_key"])),
    }
    meta_path.write_text(json.dumps(meta_bad_diff))
    with pytest.raises(ValueError, match="mismatch between L8 and L0"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_bad_diff",
            freeze_path=valid_freeze,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "prov01", seed=42),
        )

    # 4. Record key wrong format raises ValueError
    meta_bad_fmt = copy.deepcopy(meta_dict)
    meta_bad_fmt["record_key"][0] = "bad_format_key"
    meta_path.write_text(json.dumps(meta_bad_fmt))
    with pytest.raises(ValueError, match="does not match"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_bad_fmt",
            freeze_path=valid_freeze,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "prov01", seed=42),
        )

    # 5. Record key wrong suffix (label mismatch) raises ValueError
    meta_bad_sfx = copy.deepcopy(meta_dict)
    # y[0] is 0, so suffix 1 mismatches y[0]
    meta_bad_sfx["record_key"][0] = "persistence_v3:1:1"
    meta_path.write_text(json.dumps(meta_bad_sfx))
    with pytest.raises(ValueError, match="does not match y"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_bad_sfx",
            freeze_path=valid_freeze,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "prov01", seed=42),
        )

    # 6. Duplicate record key raises ValueError (index 2 has y[2] == y[0] == 0)
    meta_bad_dup = copy.deepcopy(meta_dict)
    meta_bad_dup["record_key"][2] = meta_bad_dup["record_key"][0]
    meta_path.write_text(json.dumps(meta_bad_dup))
    with pytest.raises(ValueError, match="Duplicate record_key"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_bad_dup",
            freeze_path=valid_freeze,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "prov01", seed=42),
        )

    meta_path.write_text(meta_orig)


# ============================================================================
# Gate O10: No Leak Scanner on Full Fixture Output
# ============================================================================


def test_gate_o10_no_leak_on_full_fixture_output(tmp_path: Path):
    """Gate O10: no PASS/FAIL/raw_p/holm_p strings anywhere in control.json (with final_status included)."""
    runs_dir = tmp_path / "runs"
    b_l8, b_l0 = make_synthetic_persistence_records(seed=42)
    sw_l8 = run_probe_sweep(b_l8, seed=42, tau_max=3, k_values=(4,), include_samedoc=True)
    sw_l0 = run_probe_sweep(b_l0, seed=42, tau_max=3, k_values=(4,), include_samedoc=False)

    run_id = "s1-persistence-leak01"
    score_test(run_id, {"L8": sw_l8, "L0": sw_l0}, _test_only_runs_dir_override=runs_dir)
    freeze_file = make_valid_test_freeze(tmp_path / "freeze_leak.yaml", "leak01", bootstrap_B=10000, bootstrap_seed=42)

    # Create dummy gap.json
    gap_dir = runs_dir / "gap_run"
    gap_dir.mkdir(parents=True)
    gap_data = {
        "seed": 42,
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-leak01", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-leak01", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }
    with open(gap_dir / "gap.json", "w") as f:
        json.dump(gap_data, f)

    ctrl = run_persistence_control_report(
        run_id=run_id,
        out_run_id="out_leak",
        gap_run_id="gap_run",
        freeze_path=freeze_file,
        runs_dir=runs_dir,
    )

    # Validate no forbidden keys or substrings
    validate_no_leak_or_verdict_strings(ctrl)


# ============================================================================
# Gate D4: select_best_single from SELECT metadata only
# ============================================================================


def test_gate_d4_select_best_single_only_reads_select():
    """Gate D4: select_best_single computed from SELECT metadata only.
    Metadata with test AUROC >= 0.97 but select < 0.97 gives ceiling False;
    reverse gives ceiling True.
    """
    cfg = gap.VerdictConfig()
    gap_json = {
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-f01", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-f01", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }

    # Case A: select < 0.97 (e.g. 0.85) -> ceiling False
    ctrl_a = {
        "run_id": "s1-persistence-f01",
        "B": 10000,
        "seed": 42,
        "select_best_single": 0.85,
        "flags": {"floor": False, "ceiling": False},
        "D_L8": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
        "D8_minus_D0": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
        "S": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
    }
    res_a = final_status(gap_json, ctrl_a, cfg=cfg)
    assert res_a["per_behavior"]["structural"]["status"] != "uninformative"

    # Case B: select >= 0.97 (e.g. 0.98) -> ceiling True -> uninformative
    ctrl_b = {
        "run_id": "s1-persistence-f01",
        "B": 10000,
        "seed": 42,
        "select_best_single": 0.98,
        "flags": {"floor": False, "ceiling": True},
        "D_L8": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
        "D8_minus_D0": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
        "S": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
    }
    res_b = final_status(gap_json, ctrl_b, cfg=cfg)
    assert res_b["per_behavior"]["structural"]["status"] == "uninformative"


# ============================================================================
# Prompt 25 Part B: Pair Partition Consistency
# ============================================================================


def test_part_b1_pair_partition_consistency(tmp_path: Path):
    """Part B1: Require partition of records by meta['pair'] equals partition by record_key pair_id.
    A fixture where two same-label records are swapped across pairs 1 and 3 passes every old check
    (pair sizes=2, labels={0, 1}, record_key suffixes match y, unique, each pair_id twice),
    but must now raise ValueError.
    """
    runs_dir = tmp_path / "runs"
    b_l8, b_l0 = make_synthetic_persistence_records(N=400, seed=42)
    sw_l8 = run_probe_sweep(b_l8, seed=42, tau_max=3, k_values=(4,), include_samedoc=True)
    sw_l0 = run_probe_sweep(b_l0, seed=42, tau_max=3, k_values=(4,), include_samedoc=False)

    run_id = "s1-persistence-partb01"
    score_test(run_id, {"L8": sw_l8, "L0": sw_l0}, _test_only_runs_dir_override=runs_dir)
    freeze_file = make_valid_test_freeze(tmp_path / "freeze_b1.yaml", "partb01", bootstrap_B=10000, bootstrap_seed=42)

    meta_path = runs_dir / run_id / "test_metadata.json"
    with open(meta_path) as f:
        meta_dict = json.load(f)

    # In test split, swap record 0 and record 4 in meta['pair']
    # Both records have y=0. Both pair_151 and pair_153 still have exactly 2 records with labels {0, 1}!
    meta_corrupted = copy.deepcopy(meta_dict)
    meta_corrupted["pair"][0], meta_corrupted["pair"][4] = (
        meta_corrupted["pair"][4],
        meta_corrupted["pair"][0],
    )
    meta_path.write_text(json.dumps(meta_corrupted))

    with pytest.raises(ValueError, match="Partition of records by meta\\['pair'\\] does not match partition"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_partb",
            freeze_path=freeze_file,
            runs_dir=runs_dir,
            gap_run_id=make_gap_run(runs_dir, "partb01", seed=42),
        )


# ============================================================================
# Prompt 25 Part C: Finalized Requires Clean Quality Flags
# ============================================================================


def test_part_c_quality_flags_block_finalization():
    """Part C:
    - All-null with unconverged: True -> not finalized (sentence contains 'unconverged' and 'provisional').
    - All-null with c_at_edge: True -> not finalized (sentence contains 'c_at_edge' and 'provisional').
    - All-null with skip_rate: True -> not finalized (sentence contains 'skip_rate' and 'provisional').
    - All-null with all three False -> finalized.
    - bias_G, bias_S, bias_G_entities set with quality flags False -> finalized (reported only).
    - Boundary combos with gap winners (only entities won in gap analysis, entities control null).
    """
    valid_gap = {
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-v1", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-v1", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }

    base_ctrl = {
        "run_id": "s1-persistence-v1",
        "B": 10000,
        "seed": 42,
        "select_best_single": 0.80,
        "flags": {
            "floor": False,
            "ceiling": False,
            "unconverged": False,
            "c_at_edge": False,
            "skip_rate": False,
            "bias_G": False,
            "bias_S": False,
            "bias_G_entities": False,
        },
        "D_L8": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},  # null
        "D8_minus_D0": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},  # null
        "S": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
    }

    # 1. Clean flags -> finalized
    res_clean = final_status(valid_gap, base_ctrl)
    assert "finalized" in res_clean["sentence"]
    assert res_clean["sentence"] == "Persistence control is null; confirmatory verdict is finalized."

    # 2. unconverged True -> not finalized
    c_unconv = copy.deepcopy(base_ctrl)
    c_unconv["flags"]["unconverged"] = True
    res_unconv = final_status(valid_gap, c_unconv)
    assert "finalized" not in res_unconv["sentence"]
    assert "unconverged" in res_unconv["sentence"]
    assert "verdict remains provisional" in res_unconv["sentence"]

    # 3. c_at_edge True -> not finalized
    c_edge = copy.deepcopy(base_ctrl)
    c_edge["flags"]["c_at_edge"] = True
    res_edge = final_status(valid_gap, c_edge)
    assert "finalized" not in res_edge["sentence"]
    assert "c_at_edge" in res_edge["sentence"]
    assert "verdict remains provisional" in res_edge["sentence"]

    # 4. skip_rate True -> not finalized
    c_skip = copy.deepcopy(base_ctrl)
    c_skip["flags"]["skip_rate"] = True
    res_skip = final_status(valid_gap, c_skip)
    assert "finalized" not in res_skip["sentence"]
    assert "skip_rate" in res_skip["sentence"]
    assert "verdict remains provisional" in res_skip["sentence"]

    # 5. bias flags set, but quality flags False -> finalized
    c_bias = copy.deepcopy(base_ctrl)
    c_bias["flags"]["bias_G"] = True
    c_bias["flags"]["bias_S"] = True
    c_bias["flags"]["bias_G_entities"] = True
    res_bias = final_status(valid_gap, c_bias)
    assert "finalized" in res_bias["sentence"]

    # 6. Only entities won in gap analysis, entities control is null:
    gap_only_ent = copy.deepcopy(valid_gap)
    gap_only_ent["behaviors"]["structural"]["primary_gap_G"]["passed"] = False
    gap_only_ent["behaviors"]["entities"]["primary_gap_G"]["passed"] = True

    # With clean quality flags -> finalized
    res_ent_clean = final_status(gap_only_ent, base_ctrl)
    assert "finalized" in res_ent_clean["sentence"]

    # With skip_rate True -> provisional
    res_ent_skip = final_status(gap_only_ent, c_skip)
    assert "finalized" not in res_ent_skip["sentence"]
    assert "skip_rate" in res_ent_skip["sentence"]


# ============================================================================
# Prompt 25 Part D: Sentence Names Downgraded Behaviors
# ============================================================================


def test_part_d_sentence_names_downgraded_behaviors():
    """Part D:
    When any behavior is downgraded, sentence names which behavior(s):
    - Both won, only structural downgraded -> names structural, entities win kept.
    - Both won, both downgraded -> names structural, entities.
    - Leak scanner passes (never contains PASS/FAIL/passed).
    """
    valid_gap = {
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-v1", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-v1", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }

    # Case 1: Both won, only structural downgraded
    ctrl1 = {
        "run_id": "s1-persistence-v1",
        "B": 10000,
        "seed": 42,
        "select_best_single": 0.80,
        "flags": {"floor": False, "ceiling": False},
        "D_L8": {"point": 0.04, "ci_2_5": 0.02, "ci_97_5": 0.06},  # structural -> downgrade
        "D8_minus_D0": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},  # entities -> null
        "S": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
    }
    res1 = final_status(valid_gap, ctrl1)
    assert res1["sentence"] == "Not distinguishable from persistence for: structural; entities win kept."
    assert res1["per_behavior"]["structural"]["win_kept"] is False
    assert res1["per_behavior"]["entities"]["win_kept"] is True
    validate_no_leak_or_verdict_strings(res1)

    # Case 2: Both won, both downgraded
    ctrl2 = copy.deepcopy(ctrl1)
    ctrl2["D8_minus_D0"] = {"point": 0.04, "ci_2_5": 0.02, "ci_97_5": 0.06}  # entities -> downgrade
    res2 = final_status(valid_gap, ctrl2)
    assert res2["sentence"] == "Not distinguishable from persistence for: structural, entities; confirmatory verdict downgraded."
    assert res2["per_behavior"]["structural"]["win_kept"] is False
    assert res2["per_behavior"]["entities"]["win_kept"] is False
    validate_no_leak_or_verdict_strings(res2)


# ============================================================================
# Prompt 30: gap_run_id required (Part 3) and strict ints (Part 6a)
# ============================================================================

import shutil  # noqa: E402
import sys  # noqa: E402


@pytest.fixture(scope="module")
def _p30_persistence_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One small persistence run (N=400) built once and copied per test."""
    base = tmp_path_factory.mktemp("p30_control_template")
    runs_dir = base / "runs"
    b_l8, b_l0 = make_synthetic_persistence_records(N=400, seed=42)
    sw_l8 = run_probe_sweep(b_l8, seed=42, tau_max=3, k_values=(4,), include_samedoc=True)
    sw_l0 = run_probe_sweep(b_l0, seed=42, tau_max=3, k_values=(4,), include_samedoc=False)
    score_test("s1-persistence-p30a", {"L8": sw_l8, "L0": sw_l0}, _test_only_runs_dir_override=runs_dir)
    return base


@pytest.fixture
def p30_env(_p30_persistence_run: Path, tmp_path: Path) -> tuple[Path, Path, str]:
    work = tmp_path / "work"
    shutil.copytree(_p30_persistence_run, work)
    runs_dir = work / "runs"
    freeze_file = make_valid_test_freeze(work / "freeze.yaml", "p30a", bootstrap_B=10000, bootstrap_seed=42)
    return runs_dir, freeze_file, "s1-persistence-p30a"


@pytest.mark.parametrize("missing", [None, "", "   "])
def test_p30_part3_gap_run_id_required_before_ledger(p30_env, missing):
    """Part 3: None or empty gap_run_id raises ValueError and no CONTROL_READ exists afterwards."""
    runs_dir, freeze_file, run_id = p30_env
    with pytest.raises(ValueError, match="gap_run_id is required"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_p30",
            gap_run_id=missing,
            freeze_path=freeze_file,
            runs_dir=runs_dir,
        )
    assert not (runs_dir / run_id / "CONTROL_READ").exists()
    assert not (runs_dir / "out_p30" / "control.json").exists()


def test_p30_part3_with_gap_run_id_succeeds(p30_env):
    """Part 3: the same fixture with a valid gap_run_id runs end to end and completes the ledger."""
    runs_dir, freeze_file, run_id = p30_env
    ctrl = run_persistence_control_report(
        run_id=run_id,
        out_run_id="out_p30",
        gap_run_id=make_gap_run(runs_dir, "p30a", seed=42),
        freeze_path=freeze_file,
        runs_dir=runs_dir,
    )
    assert ctrl["final_status"] is not None
    assert json.loads((runs_dir / run_id / "CONTROL_READ").read_text())["status"] == "completed"


def test_p30_part3_cli_requires_gap_run_id(monkeypatch: pytest.MonkeyPatch, capsys):
    """Part 3: the CLI exits with a usage error when --gap-run-id is omitted."""
    monkeypatch.setattr(
        sys, "argv", ["control_report", "--run-id", "s1-persistence-x", "--out-run-id", "out_x"]
    )
    with pytest.raises(SystemExit) as exc_info:
        control_report_main()
    assert exc_info.value.code == 2
    assert "--gap-run-id" in capsys.readouterr().err


@pytest.mark.parametrize(
    "key,bad",
    [
        ("bootstrap_B", True),
        ("bootstrap_B", 10000.0),
        ("bootstrap_seed", True),
        ("bootstrap_seed", 42.0),
    ],
)
def test_p30_part6a_freeze_bool_or_float_raises(p30_env, key: str, bad: Any):
    """Part 6a: bool or float bootstrap_B / bootstrap_seed in the freeze raises ValueError, no ledger."""
    runs_dir, freeze_file, run_id = p30_env
    data = yaml.safe_load(freeze_file.read_text())
    data[key] = bad
    freeze_file.write_text(yaml.dump(data))
    with pytest.raises(ValueError, match="must be an int"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_p30",
            gap_run_id=make_gap_run(runs_dir, "p30a", seed=42),
            freeze_path=freeze_file,
            runs_dir=runs_dir,
        )
    assert not (runs_dir / run_id / "CONTROL_READ").exists()


@pytest.mark.parametrize("key,bad", [("seed", 42.0), ("seed", True), ("B", 10000.0), ("B", True)])
def test_p30_part6a_gap_json_bool_or_float_raises(p30_env, key: str, bad: Any):
    """Part 6a: bool or float seed / B in gap.json raises ValueError (int() used to coerce), no ledger."""
    runs_dir, freeze_file, run_id = p30_env
    gap_run_id = make_gap_run(runs_dir, "p30a", seed=42)
    gap_file = runs_dir / gap_run_id / "gap.json"
    gap_data = json.loads(gap_file.read_text())
    gap_data[key] = bad
    gap_file.write_text(json.dumps(gap_data))
    with pytest.raises(ValueError, match="must be an int"):
        run_persistence_control_report(
            run_id=run_id,
            out_run_id="out_p30",
            gap_run_id=gap_run_id,
            freeze_path=freeze_file,
            runs_dir=runs_dir,
        )
    assert not (runs_dir / run_id / "CONTROL_READ").exists()


@pytest.mark.parametrize("bad", [True, 10000.0])
def test_p30_part6a_final_status_float_or_bool_B_raises(bad: Any):
    """Part 6a: final_status refuses a bool or float B in control_json or gap_json."""
    gap_json = {
        "B": 10000,
        "behaviors": {
            "structural": {"run_id": "s1-structural-f01", "primary_gap_G": {"passed": True}},
            "entities": {"run_id": "s1-entities-f01", "primary_gap_G": {"passed": True}},
        },
        "verdict": {"h1_status": "supported"},
    }
    ctrl = {
        "run_id": "s1-persistence-f01",
        "B": 10000,
        "seed": 42,
        "select_best_single": 0.85,
        "flags": {"floor": False, "ceiling": False},
        "D_L8": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
        "D8_minus_D0": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
        "S": {"point": 0.01, "ci_2_5": 0.005, "ci_97_5": 0.02},
    }
    final_status(gap_json, ctrl)  # control: valid ints pass

    bad_ctrl = copy.deepcopy(ctrl)
    bad_ctrl["B"] = bad
    with pytest.raises(ValueError, match="control_json\\['B'\\] must be an int"):
        final_status(gap_json, bad_ctrl)

    bad_gap = copy.deepcopy(gap_json)
    bad_gap["B"] = bad
    with pytest.raises(ValueError, match="gap_json\\['B'\\] must be an int"):
        final_status(bad_gap, ctrl)
