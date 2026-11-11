"""Benjamini-Hochberg (BH-FDR) secondary descriptive family reader and candidate counts.

Descriptive only; never feeds a confirmatory hypothesis verdict.
Reads test_metadata.json per confirmatory behavior, FREEZE configuration, and gap.json for cross-checks.
Enforces that the secondary family size m is fixed from FREEZE.
Reports Benjamini-Hochberg adjusted q-values at bh_q for descriptive comparisons.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from stsae.measure import gap
from stsae.measure.control_report import require_strict_int, validate_no_leak_or_verdict_strings
from stsae.measure.extract import compute_file_sha256
from stsae.measure.gap import fast_auroc
from stsae.measure.run_behavior import get_git_commit

ALLOWED_BH_LABELS: frozenset[str] = frozenset({"G_K2", "G_K6", "G_K8", "S_K4"})
CONTROL_CANDIDATES_IN_MAX: int = 1  # 1 matched control candidate compared against single(tau*) in D
# Behaviors constant required by prompt 26 (docs/prompts/26_bh_candidate_count_reader.md): the behavior selection
# itself is a researcher degree of freedom. See docs/stage1_issues.md ("5 candidates considered -> 2 confirmatory");
# langswitch and persistence are descriptive only and never confirmatory.
BEHAVIORS_CONSIDERED_TO_CONFIRMATORY: str = "5 candidates considered -> 2 confirmatory"
ANCHOR_ATOL: float = 1e-12  # reader-vs-gap.json agreement is exact: rtol=0, atol=1e-12
ANCHOR_K_VALUES: tuple[int, ...] = (2, 6, 8)  # window_untied_K_K / control_K_K AUROCs stored by gap.py under descriptive
REQUIRED_FREEZE_KEYS: tuple[str, ...] = (
    "freeze_id",
    "bootstrap_B",
    "bootstrap_seed",
    "primary_family",
    "bh_family",
    "bh_q",
    "k_values",
    "hooks",
    "tau_max",
)


def bootstrap_p_value(samples: np.ndarray | list[float]) -> float:
    """Compute one-sided bootstrap p-value for H0: theta <= 0 vs H1: theta > 0.

    Formula: (1 + #{s <= 0}) / (n + 1)
    """
    arr = np.asarray(samples, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot compute bootstrap p-value from empty samples")
    return float((1 + np.sum(arr <= 0)) / (n + 1))


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute step-up Benjamini-Hochberg adjusted q-values.

    Preserves original list order, ensures monotonicity in sorted order,
    and caps all values at 1.0. For m=1, returns [p_0].
    Handles ties smoothly via backward cumulative minimum.
    """
    m = len(p_values)
    if m == 0:
        return []
    if m == 1:
        return [min(1.0, max(0.0, float(p_values[0])))]

    # Sort p-values with their original indices
    sorted_pairs = sorted(enumerate(p_values), key=lambda x: x[1])
    q_sorted = [0.0] * m
    cum_min = 1.0

    # Step-up backward recursion: rank from m down to 1
    for rank in range(m, 0, -1):
        idx = rank - 1
        p = sorted_pairs[idx][1]
        val = (m / rank) * p
        cum_min = min(cum_min, val)
        q_sorted[idx] = min(1.0, max(0.0, float(cum_min)))

    # Restore to original member order
    q_values = [0.0] * m
    for (orig_idx, _), q in zip(sorted_pairs, q_sorted):
        q_values[orig_idx] = q

    return q_values


def derive_candidate_counts(
    freeze: dict[str, Any],
    metadata: dict[str, Any],
    m: int,
) -> dict[str, Any]:
    """Derive candidate counts block from FREEZE parameters and loaded metadata."""
    if "scores" in metadata:
        meta_list = [metadata]
    elif isinstance(metadata, dict) and metadata:
        meta_list = list(metadata.values())
    else:
        raise ValueError("metadata must be a metadata dict or mapping of behavior metadata dicts")

    single_offsets_counts = []
    k_fitted_counts = []

    for meta in meta_list:
        scores_L8 = meta.get("scores", {}).get("L8", {})
        conf_tau_keys = [
            k for k in scores_L8.keys()
            if k.startswith("single_tau_")
            and k[len("single_tau_"):].isdigit()
            and int(k[len("single_tau_"):]) <= gap.CONFIRMATORY_TAU_MAX
        ]
        n_conf_taus = len(conf_tau_keys)
        if n_conf_taus != gap.CONFIRMATORY_TAU_MAX + 1:
            raise ValueError(
                f"L8 metadata must contain exactly {gap.CONFIRMATORY_TAU_MAX + 1} confirmatory single_tau "
                f"columns (0..{gap.CONFIRMATORY_TAU_MAX}), found {n_conf_taus}: {sorted(conf_tau_keys)}"
            )
        single_offsets_counts.append(n_conf_taus)

        distinct_k = {
            k[len("window_untied_K_"):]
            for k in scores_L8.keys()
            if k.startswith("window_untied_K_")
        }
        k_fitted_counts.append(len(distinct_k))

    # Prompt 30 Part 6b: k_fitted must agree across behaviors and with the freeze k_values
    if len(set(k_fitted_counts)) != 1:
        raise ValueError(f"k_fitted differs across behaviors: {k_fitted_counts}")
    n_freeze_k = len(freeze.get("k_values", []))
    if k_fitted_counts[0] != n_freeze_k:
        raise ValueError(
            f"k_fitted={k_fitted_counts[0]} in L8 metadata != len(freeze k_values)={n_freeze_k}"
        )

    single_offsets = single_offsets_counts[0]
    control_candidates_in_max = CONTROL_CANDIDATES_IN_MAX
    tau_star_selection_pool = single_offsets
    k_fitted = k_fitted_counts[0]
    k_confirmatory = 1
    hooks_extracted = len(freeze.get("hooks", []))
    hooks_confirmatory = 1
    behaviors_count = BEHAVIORS_CONSIDERED_TO_CONFIRMATORY

    return {
        "single_offsets": int(single_offsets),
        "control_candidates_in_max": int(control_candidates_in_max),
        "tau_star_selection_pool": int(tau_star_selection_pool),
        "k_fitted": int(k_fitted),
        "k_confirmatory": int(k_confirmatory),
        "hooks_extracted": int(hooks_extracted),
        "hooks_confirmatory": int(hooks_confirmatory),
        "behaviors_considered_to_confirmatory": behaviors_count,
        "bh_family_members_m": int(m),
    }


def _summarize_samples(samples: list[float], point: float) -> dict[str, float]:
    """Point, 95% percentile CI and one-sided bootstrap p-value for one statistic."""
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "point": float(point),
        "ci_2_5": float(np.percentile(arr, 2.5)),
        "ci_97_5": float(np.percentile(arr, 97.5)),
        "p_value": bootstrap_p_value(arr),
    }


def _rewrite_bh_ledger(path: Path, payload: dict[str, Any]) -> None:
    """Atomically rewrite the BH_READ ledger (same pattern as control_report's CONTROL_READ)."""
    tmp = path.parent / "BH_READ.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({**payload, "utc_time": datetime.now(timezone.utc).isoformat()}, f, indent=2)
    tmp.replace(path)


def run_bh_report(
    freeze_id: str | None = None,
    out_run_id: str = "default_bh_out",
    gap_run_id: str | None = None,
    freeze_path: str | Path | None = None,
    runs_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Benjamini-Hochberg reader and write runs/<out_run_id>/bh.json."""
    repo_root = gap.find_repo_root()

    # 1. Resolve and load FREEZE file
    if freeze_path is None:
        freeze_file = repo_root / "configs" / "stage1" / "FREEZE.yaml"
    else:
        freeze_file = Path(freeze_path)

    if not freeze_file.exists():
        raise FileNotFoundError(f"FREEZE file not found at {freeze_file}")

    with open(freeze_file, "r", encoding="utf-8") as f:
        freeze = yaml.safe_load(f)
    if not isinstance(freeze, dict):
        raise ValueError(f"FREEZE file at {freeze_file} must be a YAML mapping.")

    # Validate all required freeze keys fail-closed
    for key in REQUIRED_FREEZE_KEYS:
        if key not in freeze or freeze[key] is None:
            raise ValueError(f"Missing required freeze key '{key}' in {freeze_file}")

    f_id = str(freeze["freeze_id"])
    if freeze_id is not None and freeze_id != f_id:
        raise ValueError(
            f"Provided freeze_id '{freeze_id}' does not match FREEZE file freeze_id '{f_id}'"
        )
    freeze_id = f_id

    # Validate bh_q in (0, 1)
    try:
        bh_q = float(freeze["bh_q"])
    except (TypeError, ValueError) as err:
        raise ValueError(f"bh_q must be a float, got {freeze.get('bh_q')}") from err

    if not (0.0 < bh_q < 1.0):
        raise ValueError(f"bh_q must be strictly in (0, 1), got {bh_q}")

    # Validate bootstrap_B >= MIN_B
    B = require_strict_int(freeze["bootstrap_B"], "freeze bootstrap_B")
    if B < gap.MIN_B:
        raise ValueError(f"bootstrap_B={B} is less than MIN_B={gap.MIN_B}")
    seed = require_strict_int(freeze["bootstrap_seed"], "freeze bootstrap_seed")

    # Validate bh_family
    bh_family = list(freeze["bh_family"])
    if not bh_family:
        raise ValueError("bh_family cannot be empty")
    if len(bh_family) != len(set(bh_family)):
        raise ValueError(f"bh_family contains duplicate labels: {bh_family}")
    for lbl in bh_family:
        if lbl not in ALLOWED_BH_LABELS:
            raise ValueError(
                f"bh_family contains invalid label '{lbl}'. Allowed: {sorted(ALLOWED_BH_LABELS)}"
            )

    # Validate primary_family
    primary_family = list(freeze["primary_family"])
    if sorted(primary_family) != ["entities", "structural"]:
        raise ValueError(
            f"primary_family must be exactly ['structural', 'entities'], got {primary_family}"
        )

    # Validate hooks and k_values
    hooks = list(freeze["hooks"])
    if 9 not in hooks:
        raise ValueError(f"Confirmatory hook 9 missing from FREEZE hooks: {hooks}")
    k_values = list(freeze["k_values"])
    for req_k in (2, 4, 6, 8):
        if req_k not in k_values:
            raise ValueError(f"Required K={req_k} missing from FREEZE k_values: {k_values}")

    m = len(primary_family) * len(bh_family)

    # 2. Prepare output directory and refuse overwrite of existing bh.json
    out_dir = gap.resolve_run_dir(out_run_id, runs_dir=runs_dir)
    bh_json_path = out_dir / "bh.json"
    if bh_json_path.exists():
        raise FileExistsError(f"bh.json already exists at {bh_json_path}; refusing to overwrite.")

    # 3. Resolve and load gap.json for cross-checks
    if gap_run_id is None:
        gap_run_id = f"s1-gap-{freeze_id}"
    gap_dir = gap.resolve_run_dir(gap_run_id, runs_dir=runs_dir)
    gap_file = gap_dir / "gap.json"
    if not gap_file.exists():
        raise FileNotFoundError(f"gap.json not found in run '{gap_run_id}' at {gap_file}")

    with open(gap_file, "r", encoding="utf-8") as f:
        gap_json = json.load(f)
    if not isinstance(gap_json, dict) or "behaviors" not in gap_json:
        raise ValueError(f"Invalid gap.json at {gap_file}; missing 'behaviors' mapping.")

    # Require seed and B match freeze
    if "seed" not in gap_json or gap_json["seed"] is None:
        raise ValueError(f"gap.json at {gap_file} missing required key 'seed'")
    if "B" not in gap_json or gap_json["B"] is None:
        raise ValueError(f"gap.json at {gap_file} missing required key 'B'")

    gap_seed = require_strict_int(gap_json["seed"], "gap_json seed")
    gap_b = require_strict_int(gap_json["B"], "gap_json B")

    if gap_seed != seed:
        raise ValueError(
            f"gap.json seed={gap_seed} != freeze bootstrap_seed={seed}. "
            f"Rerun gap.py with --seed {seed} --B {B}."
        )
    if gap_b != B:
        raise ValueError(
            f"gap.json B={gap_b} != freeze bootstrap_B={B}. "
            f"Rerun gap.py with --seed {seed} --B {B}."
        )

    # 4. Load metadata for each behavior in primary_family and verify ledgers
    meta_paths: dict[str, Path] = {}
    metadata_by_behavior: dict[str, dict[str, Any]] = {}

    for b in primary_family:
        b_run_id = f"s1-{b}-{freeze_id}"
        b_dir = gap.resolve_run_dir(b_run_id, runs_dir=runs_dir)
        ledger_path = b_dir / "TEST_READ"

        if not gap.check_ledger_completed(ledger_path):
            raise RuntimeError(
                f"TEST_READ ledger missing or incomplete for behavior '{b}' at {ledger_path}"
            )

        meta_path = b_dir / "test_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"test_metadata.json missing for behavior '{b}' at {meta_path}")

        meta_paths[b] = meta_path
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        scores_dict = meta.get("scores", {})
        if "L8" not in scores_dict or "L0" not in scores_dict:
            raise ValueError(f"Behavior '{b}' test_metadata.json must contain sweeps 'L8' and 'L0'")

        # Verify tau_star
        tau_star_meta = meta.get("tau_star")
        if not isinstance(tau_star_meta, dict) or "L8" not in tau_star_meta or "L0" not in tau_star_meta:
            raise ValueError(f"Missing 'tau_star' in metadata for behavior '{b}'")

        t_star_L8 = int(tau_star_meta["L8"])
        t_star_L0 = int(tau_star_meta["L0"])
        if t_star_L8 > gap.CONFIRMATORY_TAU_MAX or t_star_L0 > gap.CONFIRMATORY_TAU_MAX:
            raise ValueError(
                f"tau_star exceeds CONFIRMATORY_TAU_MAX={gap.CONFIRMATORY_TAU_MAX} for behavior '{b}'"
            )

        scores_L8 = scores_dict["L8"]
        scores_L0 = scores_dict["L0"]

        # Gate G-H: Validate required K sweeps {2, 6, 8} at both layers, plus K=4
        for layer_name, sc in (("L8", scores_L8), ("L0", scores_L0)):
            for k_val in (2, 4, 6, 8):
                req_win = f"window_untied_K_{k_val}"
                req_ctrl = f"control_K_{k_val}"
                if req_win not in sc:
                    raise ValueError(
                        f"Missing required probe '{req_win}' in sweep '{layer_name}' for behavior '{b}'"
                    )
                if req_ctrl not in sc:
                    raise ValueError(
                        f"Missing required probe '{req_ctrl}' in sweep '{layer_name}' for behavior '{b}'"
                    )

        # Baseline single probes
        req_single_L8 = f"single_tau_{t_star_L8}"
        req_single_L0 = f"single_tau_{t_star_L0}"
        if req_single_L8 not in scores_L8:
            raise ValueError(f"Missing required probe '{req_single_L8}' in L8 for behavior '{b}'")
        if req_single_L0 not in scores_L0:
            raise ValueError(f"Missing required probe '{req_single_L0}' in L0 for behavior '{b}'")

        # S probe requires window_tied_K_4 in L8
        if "window_tied_K_4" not in scores_L8:
            raise ValueError(f"Missing required probe 'window_tied_K_4' in L8 for behavior '{b}'")

        # Prompt 30 Part 5: every score column the reader uses must be finite and of length len(y)
        n_y = len(meta["y"])
        used_columns: list[tuple[str, str]] = [
            ("L8", req_single_L8),
            ("L0", req_single_L0),
            ("L8", "window_tied_K_4"),
        ]
        for k_val in (2, 4, 6, 8):
            for layer_name in ("L8", "L0"):
                used_columns.append((layer_name, f"window_untied_K_{k_val}"))
                used_columns.append((layer_name, f"control_K_{k_val}"))
        for layer_name, col in used_columns:
            col_arr = np.asarray(scores_dict[layer_name][col], dtype=np.float64)
            if col_arr.ndim != 1 or len(col_arr) != n_y:
                raise ValueError(
                    f"Behavior '{b}' score column '{layer_name}/{col}' has shape {col_arr.shape}, "
                    f"expected length len(y)={n_y}"
                )
            if not np.isfinite(col_arr).all():
                raise ValueError(
                    f"Behavior '{b}' score column '{layer_name}/{col}' contains non-finite values (NaN or inf)"
                )

        metadata_by_behavior[b] = meta

    # Candidate counts are derived (and validated) before the BH_READ ledger so a mismatch never burns it
    candidate_counts = derive_candidate_counts(
        freeze=freeze,
        metadata=metadata_by_behavior,
        m=m,
    )

    # 5. Bootstrap resampling per behavior (using identical seed and cluster draws as gap.py)
    # Raw replicate samples are kept in memory; no family statistic is summarised until the BH_READ ledger exists.
    raw_by_behavior: dict[str, dict[str, Any]] = {}

    for b in primary_family:
        meta = metadata_by_behavior[b]
        y = np.asarray(meta["y"], dtype=np.int64)
        clusters = np.asarray(meta["cluster"], dtype=object)
        unique_clusters = np.unique(clusters)
        unique_clusters.sort()
        M = len(unique_clusters)
        if M < 2:
            raise ValueError(f"Need at least 2 clusters for cluster bootstrap, got {M}")

        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        if n_pos == 0 or n_neg == 0:
            raise ValueError(f"Behavior '{b}' test split does not contain both classes.")

        cluster_indices = {c: np.where(clusters == c)[0] for c in unique_clusters}

        t_star_L8 = int(meta["tau_star"]["L8"])
        t_star_L0 = int(meta["tau_star"]["L0"])

        scores_L8 = meta["scores"]["L8"]
        scores_L0 = meta["scores"]["L0"]

        s_L8_single = np.asarray(scores_L8[f"single_tau_{t_star_L8}"], dtype=np.float64)
        s_L0_single = np.asarray(scores_L0[f"single_tau_{t_star_L0}"], dtype=np.float64)

        s_L8_win: dict[int, np.ndarray] = {
            k: np.asarray(scores_L8[f"window_untied_K_{k}"], dtype=np.float64) for k in (2, 4, 6, 8)
        }
        s_L8_ctrl: dict[int, np.ndarray] = {
            k: np.asarray(scores_L8[f"control_K_{k}"], dtype=np.float64) for k in (2, 4, 6, 8)
        }
        s_L8_tied_4 = np.asarray(scores_L8["window_tied_K_4"], dtype=np.float64)

        s_L0_win: dict[int, np.ndarray] = {
            k: np.asarray(scores_L0[f"window_untied_K_{k}"], dtype=np.float64) for k in (2, 4, 6, 8)
        }
        s_L0_ctrl: dict[int, np.ndarray] = {
            k: np.asarray(scores_L0[f"control_K_{k}"], dtype=np.float64) for k in (2, 4, 6, 8)
        }

        # Point estimates on full un-resampled test set
        g_point: dict[int, float] = {}
        auc_win_point: dict[int, float] = {}
        auc_ctrl_point: dict[int, float] = {}
        for k in (2, 4, 6, 8):
            auc_L8_win_pt = fast_auroc(y, s_L8_win[k])
            auc_L8_ctrl_pt = fast_auroc(y, s_L8_ctrl[k])
            auc_L8_single_pt = fast_auroc(y, s_L8_single)
            d_L8_pt = auc_L8_win_pt - max(auc_L8_single_pt, auc_L8_ctrl_pt)
            auc_win_point[k] = float(auc_L8_win_pt)
            auc_ctrl_point[k] = float(auc_L8_ctrl_pt)

            auc_L0_win_pt = fast_auroc(y, s_L0_win[k])
            auc_L0_ctrl_pt = fast_auroc(y, s_L0_ctrl[k])
            auc_L0_single_pt = fast_auroc(y, s_L0_single)
            d_L0_pt = auc_L0_win_pt - max(auc_L0_single_pt, auc_L0_ctrl_pt)

            if b == "entities":
                g_point[k] = float(d_L8_pt - d_L0_pt)
            else:
                g_point[k] = float(d_L8_pt - 0.0)

        s_point_4 = float(fast_auroc(y, s_L8_win[4]) - fast_auroc(y, s_L8_tied_4))

        # Bootstrap replicates
        rng = np.random.RandomState(seed)
        G_samples: dict[int, list[float]] = {k: [] for k in (2, 4, 6, 8)}
        S_samples: list[float] = []
        auc_win_samples: dict[int, list[float]] = {k: [] for k in ANCHOR_K_VALUES}
        auc_ctrl_samples: dict[int, list[float]] = {k: [] for k in ANCHOR_K_VALUES}
        skip_count = 0

        for _ in range(B):
            draw = rng.choice(unique_clusters, size=M, replace=True)
            idx = np.concatenate([cluster_indices[c] for c in draw])
            y_b = y[idx]
            pos_b = np.sum(y_b == 1)
            if pos_b == 0 or pos_b == len(y_b):
                skip_count += 1
                continue

            # Evaluate G_K for all K
            auc_L8_single_b = fast_auroc(y_b, s_L8_single[idx])
            auc_L0_single_b = fast_auroc(y_b, s_L0_single[idx])

            for k in (2, 4, 6, 8):
                auc_L8_win_b = fast_auroc(y_b, s_L8_win[k][idx])
                auc_L8_ctrl_b = fast_auroc(y_b, s_L8_ctrl[k][idx])
                d_L8_b = auc_L8_win_b - max(auc_L8_single_b, auc_L8_ctrl_b)
                if k in ANCHOR_K_VALUES:
                    auc_win_samples[k].append(auc_L8_win_b)
                    auc_ctrl_samples[k].append(auc_L8_ctrl_b)

                auc_L0_win_b = fast_auroc(y_b, s_L0_win[k][idx])
                auc_L0_ctrl_b = fast_auroc(y_b, s_L0_ctrl[k][idx])
                d_L0_b = auc_L0_win_b - max(auc_L0_single_b, auc_L0_ctrl_b)

                if b == "entities":
                    g_b = d_L8_b - d_L0_b
                else:
                    g_b = d_L8_b - 0.0
                G_samples[k].append(g_b)

            # Evaluate S_K4
            auc_L8_win4_b = fast_auroc(y_b, s_L8_win[4][idx])
            auc_L8_tied4_b = fast_auroc(y_b, s_L8_tied_4[idx])
            S_samples.append(auc_L8_win4_b - auc_L8_tied4_b)

        n_valid = len(S_samples)
        if n_valid == 0:
            raise RuntimeError(f"All {B} bootstrap replicates were skipped for behavior '{b}'")

        raw_by_behavior[b] = {
            "g_point": g_point,
            "s_point": s_point_4,
            "G_samples": G_samples,
            "S_samples": S_samples,
            "auc_win_point": auc_win_point,
            "auc_ctrl_point": auc_ctrl_point,
            "auc_win_samples": auc_win_samples,
            "auc_ctrl_samples": auc_ctrl_samples,
            "skip_count": int(skip_count),
        }

    # 6. Anchors against gap.json, fail-closed, exact (rtol=0, atol=1e-12), BEFORE the BH_READ ledger.
    # Compared for every member the reader computes: G_K4 / S_K4 point, CI and raw p; skip count;
    # L8 window_untied_K_{2,6,8} and control_K_{2,6,8} AUROC point and CI.
    g_stats_by_behavior: dict[str, dict[int, dict[str, float]]] = {}
    s_stats_by_behavior: dict[str, dict[str, float]] = {}
    skipped_replicates_by_behavior: dict[str, int] = {}

    def _check_anchor(b: str, metric_name: str, our_val: float, gap_val: Any) -> None:
        if (
            isinstance(gap_val, bool)
            or not isinstance(gap_val, (int, float))
            or not np.isfinite(gap_val)
            or not np.isclose(our_val, gap_val, rtol=0, atol=ANCHOR_ATOL)
        ):
            raise ValueError(
                f"Cross-check mismatch for {b} {metric_name}: calculated {our_val} != gap.json {gap_val}"
            )

    for b in primary_family:
        if b not in gap_json["behaviors"]:
            raise ValueError(f"gap.json missing behavior '{b}' required for cross-checks.")
        b_gap = gap_json["behaviors"][b]
        gap_G = b_gap.get("primary_gap_G", {})
        gap_S = b_gap.get("secondary_gap_S", {})
        gap_desc = b_gap.get("descriptive", {})
        raw = raw_by_behavior[b]

        g4 = _summarize_samples(raw["G_samples"][4], raw["g_point"][4])
        s4 = _summarize_samples(raw["S_samples"], raw["s_point"])

        for metric_name, our_val, gap_val in (
            ("primary_gap_G.point", g4["point"], gap_G.get("point_estimate")),
            ("primary_gap_G.ci_2_5", g4["ci_2_5"], gap_G.get("ci_2_5")),
            ("primary_gap_G.ci_97_5", g4["ci_97_5"], gap_G.get("ci_97_5")),
            ("primary_gap_G.raw_p", g4["p_value"], gap_G.get("raw_p")),
            ("secondary_gap_S.point", s4["point"], gap_S.get("point_estimate")),
            ("secondary_gap_S.ci_2_5", s4["ci_2_5"], gap_S.get("ci_2_5")),
            ("secondary_gap_S.ci_97_5", s4["ci_97_5"], gap_S.get("ci_97_5")),
            ("secondary_gap_S.raw_p", s4["p_value"], gap_S.get("raw_p")),
            ("skip_count", float(raw["skip_count"]), b_gap.get("skip_count")),
        ):
            _check_anchor(b, metric_name, our_val, gap_val)

        for k in ANCHOR_K_VALUES:
            for prefix, point_map, sample_map in (
                ("window_untied", raw["auc_win_point"], raw["auc_win_samples"]),
                ("control", raw["auc_ctrl_point"], raw["auc_ctrl_samples"]),
            ):
                name = f"{prefix}_K_{k}"
                auc_st = _summarize_samples(sample_map[k], point_map[k])
                gap_entry = gap_desc.get(name) if isinstance(gap_desc, dict) else None
                if not isinstance(gap_entry, dict):
                    raise ValueError(
                        f"Cross-check mismatch for {b} descriptive.{name}: gap.json has no descriptive entry"
                    )
                for field, our_val in (
                    ("point_estimate", auc_st["point"]),
                    ("ci_2_5", auc_st["ci_2_5"]),
                    ("ci_97_5", auc_st["ci_97_5"]),
                ):
                    _check_anchor(b, f"descriptive.{name}.{field}", our_val, gap_entry.get(field))

        g_stats_by_behavior[b] = {4: g4}
        s_stats_by_behavior[b] = s4
        skipped_replicates_by_behavior[b] = int(raw["skip_count"])

    # 7. BH_READ one-shot ledger (Prompt 30 Part 4): created only after every validation and anchor passed
    bh_read_path = gap_dir / "BH_READ"
    ledger_base: dict[str, Any] = {
        "freeze_sha256": compute_file_sha256(freeze_file),
        "bh_family": list(bh_family),
        "bh_q": float(bh_q),
        "out_run_id": out_run_id,
    }
    ledger_exists_msg = (
        f"BH already read for this gap run; the lead removes the ledger by hand and logs why: {bh_read_path}"
    )
    if bh_read_path.exists():
        raise ValueError(ledger_exists_msg)
    try:
        with open(bh_read_path, "x", encoding="utf-8") as f:
            json.dump(
                {**ledger_base, "utc_time": datetime.now(timezone.utc).isoformat(), "status": "started"},
                f,
                indent=2,
            )
    except FileExistsError as err:
        raise ValueError(ledger_exists_msg) from err

    try:
        # 8. Remaining bootstrap statistics for the secondary family (K=2,6,8); K=4 summaries already exist
        for b in primary_family:
            raw = raw_by_behavior[b]
            for k in (2, 6, 8):
                g_stats_by_behavior[b][k] = _summarize_samples(raw["G_samples"][k], raw["g_point"][k])

        cross_checks = {
            b: {
                "G_K4": {
                    "point": g_stats_by_behavior[b][4]["point"],
                    "ci_2_5": g_stats_by_behavior[b][4]["ci_2_5"],
                    "ci_97_5": g_stats_by_behavior[b][4]["ci_97_5"],
                },
                "S_K4": {
                    "point": s_stats_by_behavior[b]["point"],
                    "ci_2_5": s_stats_by_behavior[b]["ci_2_5"],
                    "ci_97_5": s_stats_by_behavior[b]["ci_97_5"],
                },
                "n_skipped_replicates": skipped_replicates_by_behavior[b],
            }
            for b in primary_family
        }

        # 9. Construct secondary family results in declared order and apply BH
        family_results: list[dict[str, Any]] = []
        for b in primary_family:
            for lbl in bh_family:
                if lbl == "G_K2":
                    st = g_stats_by_behavior[b][2]
                elif lbl == "G_K6":
                    st = g_stats_by_behavior[b][6]
                elif lbl == "G_K8":
                    st = g_stats_by_behavior[b][8]
                elif lbl == "S_K4":
                    st = s_stats_by_behavior[b]
                else:
                    raise ValueError(f"Unrecognized bh_family label '{lbl}'")

                family_results.append(
                    {
                        "behavior": b,
                        "label": lbl,
                        "point": float(st["point"]),
                        "ci_2_5": float(st["ci_2_5"]),
                        "ci_97_5": float(st["ci_97_5"]),
                        "p_value": float(st["p_value"]),
                    }
                )

        if len(family_results) != m:
            raise ValueError(f"Family member count mismatch: got {len(family_results)}, expected {m}")

        p_values = [res["p_value"] for res in family_results]
        q_values = benjamini_hochberg(p_values)
        for res, q in zip(family_results, q_values):
            res["q_value"] = float(q)

        # 10. Input file SHA256 hashes
        shas: dict[str, str] = {
            f"{b}_metadata": compute_file_sha256(meta_paths[b]) for b in primary_family
        }
        shas["freeze"] = compute_file_sha256(freeze_file)
        shas["gap_json"] = compute_file_sha256(gap_file)

        output: dict[str, Any] = {
            "descriptive": True,
            "freeze_id": freeze_id,
            "bh_q": float(bh_q),
            "m": int(m),
            "B": int(B),
            "seed": int(seed),
            "n_skipped_replicates": skipped_replicates_by_behavior,
            "candidate_counts": candidate_counts,
            "family_results": family_results,
            "cross_checks": cross_checks,
            "sha256": shas,
            "git_head": get_git_commit(repo_root),
        }

        # 11. Fail closed on verdict or leak strings
        validate_no_leak_or_verdict_strings(output)

        # 12. Atomic file write; NaN/inf are refused (allow_nan=False) before anything touches disk
        out_text = json.dumps(output, indent=2, allow_nan=False)
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = out_dir / "bh.json.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(out_text)
        os.replace(tmp_path, bh_json_path)

        _rewrite_bh_ledger(bh_read_path, {**ledger_base, "status": "completed"})
    except Exception as exc:
        _rewrite_bh_ledger(
            bh_read_path,
            {**ledger_base, "status": "crashed", "exception": type(exc).__name__},
        )
        raise

    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benjamini-Hochberg secondary descriptive reader (spec v2)"
    )
    parser.add_argument("--freeze-id", type=str, default=None, help="Freeze identifier")
    parser.add_argument("--out-run-id", type=str, required=True, help="Output run ID")
    parser.add_argument("--gap-run-id", type=str, default=None, help="Run ID containing gap.json")
    parser.add_argument(
        "--freeze",
        "--freeze-file",
        dest="freeze_path",
        type=str,
        default=None,
        help="Optional FREEZE.yaml path override",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=None,
        help="Optional runs directory override",
    )
    args = parser.parse_args()

    try:
        run_bh_report(
            freeze_id=args.freeze_id,
            out_run_id=args.out_run_id,
            gap_run_id=args.gap_run_id,
            freeze_path=args.freeze_path,
            runs_dir=args.runs_dir,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
