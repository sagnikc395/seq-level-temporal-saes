"""Information gap, cluster bootstrap, Holm correction, and hypothesis verdict.

Ticket: #12 revision (spec v2).
Source of truth: docs/prompts/15_gap_bootstrap.md.
Layout: one run_id per behavior; sweeps inside are exactly L8 and L0.
Isolation: reads ONLY saved test_metadata.json and ledger file, using numpy, scipy, and stdlib.
Never trains, never touches activations, never reads real behavior data.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

DEFAULT_B = 10000
MIN_B = 10000
CONFIRMATORY_BEHAVIORS = ("structural", "entities")
ALL_BEHAVIORS = ("entities", "structural", "langswitch")
DEFAULT_ALPHA = 0.05
DEFAULT_THRESHOLD_G = 0.03
DEFAULT_THRESHOLD_S = 0.03
DEFAULT_THRESHOLD_D8 = 0.03
DEFAULT_CEILING_THRESHOLD = 0.97
DEFAULT_FLOOR_THRESHOLD = 0.65
DEFAULT_BIAS_THRESHOLD = 0.005
DEFAULT_SKIP_THRESHOLD = 0.01
PRIMARY_K = 4
CONFIRMATORY_TAU_MAX = 3
DESCRIPTIVE_K_VALUES = (2, 6, 8)
PROVISIONAL_SUFFIX = "provisional until the AxBench control (#10) is null"
DISCLOSURE_SENTENCE = (
    "The interval does not cover variance from fitting the probes, "
    "the choice of tau* and C, and the random control-donor draw."
)


@dataclass(frozen=True)
class VerdictConfig:
    """Configuration parameters for hypothesis verdict determination."""

    threshold_g: float = DEFAULT_THRESHOLD_G
    threshold_s: float = DEFAULT_THRESHOLD_S
    threshold_d8: float = DEFAULT_THRESHOLD_D8
    alpha: float = DEFAULT_ALPHA
    ceiling_threshold: float = DEFAULT_CEILING_THRESHOLD
    floor_threshold: float = DEFAULT_FLOOR_THRESHOLD
    bias_threshold: float = DEFAULT_BIAS_THRESHOLD
    skip_threshold: float = DEFAULT_SKIP_THRESHOLD
    provisional_suffix: str = PROVISIONAL_SUFFIX
    disclosure_sentence: str = DISCLOSURE_SENTENCE
    confirmatory_behaviors: tuple[str, ...] = CONFIRMATORY_BEHAVIORS


@dataclass(frozen=True)
class ParsedProbeName:
    """Parsed representation of a probe identifier."""

    raw_name: str
    kind: str  # "single", "window_untied", "window_tied", "control", "control_samedoc"
    param: int  # tau for single, K for window/control


_PROBE_NAME_REGEX = re.compile(
    r"^(?P<kind>single_tau|window_untied_K|window_tied_K|control_K|control_samedoc_K)_(?P<param>\d+)$"
)


def parse_probe_name(name: str) -> ParsedProbeName:
    """Parse probe name into kind and parameter (tau or K).

    Allowed patterns:
    - single_tau_{tau}
    - window_untied_K_{K}
    - window_tied_K_{K}
    - control_K_{K}
    - control_samedoc_K_{K}

    Raises:
        ValueError: If name does not match any allowed pattern.
    """
    m = _PROBE_NAME_REGEX.match(name)
    if not m:
        raise ValueError(
            f"Unparsable probe name: '{name}'. Expected one of: "
            f"single_tau_N, window_untied_K_K, window_tied_K_K, control_K_K, control_samedoc_K_K"
        )
    prefix = m.group("kind")
    param = int(m.group("param"))
    kind_map = {
        "single_tau": "single",
        "window_untied_K": "window_untied",
        "window_tied_K": "window_tied",
        "control_K": "control",
        "control_samedoc_K": "control_samedoc",
    }
    return ParsedProbeName(raw_name=name, kind=kind_map[prefix], param=param)


def find_repo_root(start_path: Path | None = None) -> Path:
    """Find repository root containing pyproject.toml."""
    curr = (start_path or Path(__file__)).resolve()
    for parent in [curr] + list(curr.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("Repository root could not be located: no pyproject.toml found in parent hierarchy.")


def resolve_run_dir(run_id: str, runs_dir: str | Path | None = None) -> Path:
    """Resolve target run directory and refuse paths under results/."""
    run_id_path = Path(run_id)
    if run_id_path.is_absolute() or ".." in run_id_path.parts:
        raise ValueError(f"run_id must be a simple relative directory name, got '{run_id}'")

    if runs_dir is not None:
        base = Path(runs_dir).resolve()
    else:
        repo_root = find_repo_root()
        base = (repo_root / "runs").resolve()

    target = (base / run_id).resolve()
    parts_lower = [p.lower() for p in target.parts]
    if "results" in parts_lower:
        raise ValueError(f"Run directory cannot be located under results/: {target}")
    return target


def check_ledger_completed(ledger_path: Path) -> bool:
    """Verify that TEST_READ exists and contains 'TEST_READ completed'."""
    if not ledger_path.exists():
        return False
    with open(ledger_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    return any("TEST_READ completed" in line for line in lines)


def fast_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    """Vectorised rank-based AUROC with average ranks for ties (Mann-Whitney U).

    Matches standard rank calculation exactly.
    """
    y_arr = np.asarray(y)
    s_arr = np.asarray(scores)
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires at least one positive and one negative sample.")

    ranks = rankdata(s_arr, method="average")
    sum_ranks_pos = float(np.sum(ranks[y_arr == 1]))
    u_stat = sum_ranks_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def holm_step_down(p_values: list[float] | np.ndarray) -> list[float]:
    """Holm-Bonferroni step-down procedure for family-wise error rate control.

    Args:
        p_values: Collection of raw p-values.

    Returns:
        List of adjusted p-values in the original input order, capped at 1.0.
    """
    m = len(p_values)
    if m == 0:
        return []
    if m == 1:
        return [min(1.0, max(0.0, float(p_values[0])))]

    sorted_indices = sorted(range(m), key=lambda i: p_values[i])
    sorted_p = [float(p_values[i]) for i in sorted_indices]

    adjusted_sorted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(zip(sorted_indices, sorted_p)):
        multiplier = m - rank
        val = multiplier * p_val
        running_max = max(running_max, val)
        adjusted_sorted[rank] = min(1.0, running_max)

    result = [0.0] * m
    for rank, orig_idx in enumerate(sorted_indices):
        result[orig_idx] = adjusted_sorted[rank]
    return result


def bootstrap_gap_single_behavior(
    y: np.ndarray,
    clusters: np.ndarray,
    scores_L8: dict[str, list[float]],
    scores_L0: dict[str, list[float]],
    tau_star_L8: int,
    tau_star_L0: int,
    behavior: str,
    B: int = DEFAULT_B,
    seed: int = 42,
    return_draws: bool = False,
    confirmatory_flags: dict[str, dict[str, bool]] | None = None,
    probe_types: dict[str, dict[str, str]] | None = None,
    select_best_single: float | None = None,
    converged_flags: dict[str, dict[str, bool]] | None = None,
    c_at_edge_flags: dict[str, dict[str, bool]] | None = None,
    cfg: VerdictConfig = VerdictConfig(),
) -> dict[str, Any]:
    """Execute cluster bootstrap for one behavior (spec v2).

    - Cluster units are resampled with replacement.
    - Identical cluster draws are shared across probes and between L8 and L0.
    - Single-class replicates are skipped and counted.
    - Max over (single, control) is taken inside every resample.
    - Non-confirmatory singles (tau > 3) and control_samedoc are never used in D.
    - For structural and langswitch: D_L0 := 0 for G (L0 is sanity only).
    - For entities: G = D_L8 - D_L0.
    - Computes bias = mean(G_b) - G_hat; flags if |bias| > 0.005.
    """
    y = np.asarray(y, dtype=np.int64)
    clusters = np.asarray(clusters, dtype=object)
    unique_clusters = np.unique(clusters)
    unique_clusters.sort()
    M = len(unique_clusters)
    if M < 2:
        raise ValueError(f"Need at least 2 clusters for cluster bootstrap, got {M}")

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Behavior '{behavior}' does not contain both classes in test split.")

    # Validate all probe names using parse_probe_name
    for pname in scores_L8:
        parse_probe_name(pname)
    for pname in scores_L0:
        parse_probe_name(pname)

    # Primary probe names for K=4
    pname_win_untied = f"window_untied_K_{PRIMARY_K}"
    pname_win_tied = f"window_tied_K_{PRIMARY_K}"
    pname_ctrl = f"control_K_{PRIMARY_K}"
    pname_single_L8 = f"single_tau_{tau_star_L8}"
    pname_single_L0 = f"single_tau_{tau_star_L0}"

    # Required primary probes in L8
    for req in (pname_win_untied, pname_win_tied, pname_ctrl, pname_single_L8):
        if req not in scores_L8:
            raise ValueError(f"Missing required primary probe '{req}' in L8 scores for behavior '{behavior}'")

    # Required primary probes in L0
    for req in (pname_win_untied, pname_ctrl, pname_single_L0):
        if req not in scores_L0:
            raise ValueError(f"Missing required primary probe '{req}' in L0 scores for behavior '{behavior}'")

    # Validate confirmatory and probe_type flags for single at tau*
    if confirmatory_flags is not None:
        if confirmatory_flags.get("L8", {}).get(pname_single_L8) is not True:
            raise ValueError(
                f"L8 probe '{pname_single_L8}' must have confirmatory=True in behavior '{behavior}'"
            )
        if confirmatory_flags.get("L0", {}).get(pname_single_L0) is not True:
            raise ValueError(
                f"L0 probe '{pname_single_L0}' must have confirmatory=True in behavior '{behavior}'"
            )

    if probe_types is not None:
        if probe_types.get("L8", {}).get(pname_single_L8) != "single":
            raise ValueError(
                f"L8 probe '{pname_single_L8}' must have probe_type='single' in behavior '{behavior}'"
            )
        if probe_types.get("L0", {}).get(pname_single_L0) != "single":
            raise ValueError(
                f"L0 probe '{pname_single_L0}' must have probe_type='single' in behavior '{behavior}'"
            )

    s_L8_win_untied = np.asarray(scores_L8[pname_win_untied], dtype=np.float64)
    s_L8_win_tied = np.asarray(scores_L8[pname_win_tied], dtype=np.float64)
    s_L8_single = np.asarray(scores_L8[pname_single_L8], dtype=np.float64)
    s_L8_ctrl = np.asarray(scores_L8[pname_ctrl], dtype=np.float64)

    s_L0_win_untied = np.asarray(scores_L0[pname_win_untied], dtype=np.float64)
    s_L0_single = np.asarray(scores_L0[pname_single_L0], dtype=np.float64)
    s_L0_ctrl = np.asarray(scores_L0[pname_ctrl], dtype=np.float64)

    # Point estimates on full un-resampled test set
    auc_L8_win_point = fast_auroc(y, s_L8_win_untied)
    auc_L8_tied_point = fast_auroc(y, s_L8_win_tied)
    auc_L8_single_point = fast_auroc(y, s_L8_single)
    auc_L8_ctrl_point = fast_auroc(y, s_L8_ctrl)
    d_L8_point = auc_L8_win_point - max(auc_L8_single_point, auc_L8_ctrl_point)
    s_point = auc_L8_win_point - auc_L8_tied_point

    auc_L0_win_point = fast_auroc(y, s_L0_win_untied)
    auc_L0_single_point = fast_auroc(y, s_L0_single)
    auc_L0_ctrl_point = fast_auroc(y, s_L0_ctrl)
    d_L0_point = auc_L0_win_point - max(auc_L0_single_point, auc_L0_ctrl_point)

    if behavior == "entities":
        g_point = d_L8_point - d_L0_point
    else:
        g_point = d_L8_point - 0.0

    # Descriptive probes on L8
    descriptive_probes: dict[str, np.ndarray] = {}
    for K in DESCRIPTIVE_K_VALUES:
        for prefix in ("window_untied", "window_tied", "control", "control_samedoc"):
            name = f"{prefix}_K_{K}"
            if name in scores_L8:
                descriptive_probes[name] = np.asarray(scores_L8[name], dtype=np.float64)
    if "control_samedoc_K_4" in scores_L8:
        descriptive_probes["control_samedoc_K_4"] = np.asarray(scores_L8["control_samedoc_K_4"], dtype=np.float64)
    for tau in range(4, 8):
        name = f"single_tau_{tau}"
        if name in scores_L8:
            descriptive_probes[name] = np.asarray(scores_L8[name], dtype=np.float64)

    descriptive_points = {
        pname: fast_auroc(y, arr) for pname, arr in descriptive_probes.items()
    }

    # Pre-compute cluster indices
    cluster_indices = {c: np.where(clusters == c)[0] for c in unique_clusters}

    rng = np.random.RandomState(seed)
    G_samples: list[float] = []
    S_samples: list[float] = []
    D_L8_samples: list[float] = []
    D_L0_samples: list[float] = []
    desc_samples: dict[str, list[float]] = {pname: [] for pname in descriptive_probes}
    draw_log: list[np.ndarray] = []
    skip_count = 0

    for _ in range(B):
        draw = rng.choice(unique_clusters, size=M, replace=True)
        if return_draws:
            draw_log.append(draw)

        idx = np.concatenate([cluster_indices[c] for c in draw])
        y_b = y[idx]
        pos_b = np.sum(y_b == 1)
        if pos_b == 0 or pos_b == len(y_b):
            skip_count += 1
            continue

        auc_L8_win_b = fast_auroc(y_b, s_L8_win_untied[idx])
        auc_L8_tied_b = fast_auroc(y_b, s_L8_win_tied[idx])
        auc_L8_single_b = fast_auroc(y_b, s_L8_single[idx])
        auc_L8_ctrl_b = fast_auroc(y_b, s_L8_ctrl[idx])
        d_L8_b = auc_L8_win_b - max(auc_L8_single_b, auc_L8_ctrl_b)
        s_b = auc_L8_win_b - auc_L8_tied_b

        auc_L0_win_b = fast_auroc(y_b, s_L0_win_untied[idx])
        auc_L0_single_b = fast_auroc(y_b, s_L0_single[idx])
        auc_L0_ctrl_b = fast_auroc(y_b, s_L0_ctrl[idx])
        d_L0_b = auc_L0_win_b - max(auc_L0_single_b, auc_L0_ctrl_b)

        if behavior == "entities":
            g_b = d_L8_b - d_L0_b
        else:
            g_b = d_L8_b - 0.0

        G_samples.append(g_b)
        S_samples.append(s_b)
        D_L8_samples.append(d_L8_b)
        D_L0_samples.append(d_L0_b)

        for pname, arr in descriptive_probes.items():
            desc_samples[pname].append(fast_auroc(y_b, arr[idx]))

    G_arr = np.asarray(G_samples, dtype=np.float64)
    S_arr = np.asarray(S_samples, dtype=np.float64)
    D_L8_arr = np.asarray(D_L8_samples, dtype=np.float64)
    D_L0_arr = np.asarray(D_L0_samples, dtype=np.float64)

    n_valid = len(G_arr)
    if n_valid == 0:
        raise RuntimeError(f"All {B} bootstrap replicates were skipped for behavior '{behavior}'!")

    # Langswitch gets no p-values
    if behavior == "langswitch":
        raw_p_G = None
        raw_p_S = None
    else:
        raw_p_G = float((1 + np.sum(G_arr <= 0)) / (n_valid + 1))
        raw_p_S = float((1 + np.sum(S_arr <= 0)) / (n_valid + 1))

    ci_2_5_G = float(np.percentile(G_arr, 2.5))
    ci_97_5_G = float(np.percentile(G_arr, 97.5))
    ci_lower_95_G = float(np.percentile(G_arr, 5.0))

    ci_2_5_S = float(np.percentile(S_arr, 2.5))
    ci_97_5_S = float(np.percentile(S_arr, 97.5))
    ci_lower_95_S = float(np.percentile(S_arr, 5.0))

    # Bias report
    bias_G = float(np.mean(G_arr) - g_point)
    flag_bias_G = bool(abs(bias_G) > cfg.bias_threshold)

    bias_S = float(np.mean(S_arr) - s_point)
    flag_bias_S = bool(abs(bias_S) > cfg.bias_threshold)

    desc_summary: dict[str, dict[str, float]] = {}
    for pname in descriptive_probes:
        p_arr = np.asarray(desc_samples[pname], dtype=np.float64)
        desc_summary[pname] = {
            "point_estimate": float(descriptive_points[pname]),
            "ci_2_5": float(np.percentile(p_arr, 2.5)),
            "ci_97_5": float(np.percentile(p_arr, 97.5)),
        }

    cluster_unit_map = {
        "structural": "doc_id",
        "entities": "record doc_id",
        "langswitch": "quad_id",
    }

    skip_fraction = float(skip_count / B)
    flag_skip = bool(skip_fraction > cfg.skip_threshold)

    # Probe quality flags (convergence and edge C) - must raise if missing
    probes_used_L8 = [pname_win_untied, pname_win_tied, pname_ctrl, pname_single_L8]
    probes_used_L0 = [pname_win_untied, pname_ctrl, pname_single_L0]

    if converged_flags is None or "L8" not in converged_flags or "L0" not in converged_flags:
        raise ValueError(f"Missing 'converged' flags for behavior '{behavior}'")
    for p in probes_used_L8:
        if p not in converged_flags["L8"]:
            raise ValueError(f"Missing 'converged' flag for L8 probe '{p}' in behavior '{behavior}'")
    for p in probes_used_L0:
        if p not in converged_flags["L0"]:
            raise ValueError(f"Missing 'converged' flag for L0 probe '{p}' in behavior '{behavior}'")

    all_converged = all(converged_flags["L8"][p] for p in probes_used_L8) and all(
        converged_flags["L0"][p] for p in probes_used_L0
    )
    flag_unconverged = not all_converged

    if c_at_edge_flags is None or "L8" not in c_at_edge_flags or "L0" not in c_at_edge_flags:
        raise ValueError(f"Missing 'c_at_edge' flags for behavior '{behavior}'")
    for p in probes_used_L8:
        if p not in c_at_edge_flags["L8"]:
            raise ValueError(f"Missing 'c_at_edge' flag for L8 probe '{p}' in behavior '{behavior}'")
    for p in probes_used_L0:
        if p not in c_at_edge_flags["L0"]:
            raise ValueError(f"Missing 'c_at_edge' flag for L0 probe '{p}' in behavior '{behavior}'")

    any_c_at_edge = any(c_at_edge_flags["L8"][p] for p in probes_used_L8) or any(
        c_at_edge_flags["L0"][p] for p in probes_used_L0
    )
    flag_c_at_edge = bool(any_c_at_edge)

    # Ceiling and floor flags on select best-single
    if select_best_single is None:
        raise ValueError(f"select_best_single is required for behavior '{behavior}'")

    flag_ceiling = bool(select_best_single >= cfg.ceiling_threshold)
    flag_floor = bool(select_best_single < cfg.floor_threshold)

    flags_dict = {
        "bias_G": flag_bias_G,
        "bias_S": flag_bias_S,
        "skip_rate": flag_skip,
        "unconverged": flag_unconverged,
        "c_at_edge": flag_c_at_edge,
        "ceiling": flag_ceiling,
        "floor": flag_floor,
    }

    out = {
        "behavior": behavior,
        "n_test_records": len(y),
        "n_test_clusters": M,
        "cluster_unit": cluster_unit_map.get(behavior, "cluster"),
        "n_positives": n_pos,
        "n_negatives": n_neg,
        "tau_star_L8": int(tau_star_L8),
        "tau_star_L0": int(tau_star_L0),
        "select_best_single": float(select_best_single),
        "skip_count": int(skip_count),
        "skip_fraction": skip_fraction,
        "flags": flags_dict,
        "primary_gap_G": {
            "point_estimate": float(g_point),
            "ci_2_5": ci_2_5_G,
            "ci_97_5": ci_97_5_G,
            "ci_lower_95": ci_lower_95_G,
            "raw_p": raw_p_G,
            "holm_p": None,
            "bias": bias_G,
            "passed": False,
        },
        "secondary_gap_S": {
            "point_estimate": float(s_point),
            "ci_2_5": ci_2_5_S,
            "ci_97_5": ci_97_5_S,
            "ci_lower_95": ci_lower_95_S,
            "raw_p": raw_p_S,
            "holm_p": None,
            "bias": bias_S,
            "passed": False,
        },
        "D_L8": {
            "point_estimate": float(d_L8_point),
            "ci_2_5": float(np.percentile(D_L8_arr, 2.5)),
            "ci_97_5": float(np.percentile(D_L8_arr, 97.5)),
        },
        "D_L0": {
            "point_estimate": float(d_L0_point),
            "ci_2_5": float(np.percentile(D_L0_arr, 2.5)),
            "ci_97_5": float(np.percentile(D_L0_arr, 97.5)),
            "note": "subtracted in G" if behavior == "entities" else "sanity line, not subtracted",
        },
        "descriptive": desc_summary,
    }
    if return_draws:
        out["draw_log"] = draw_log
    return out


def verdict(
    results: dict[str, Any],
    cfg: VerdictConfig = VerdictConfig(),
) -> dict[str, Any]:
    """Pure function applying hypothesis and order verdict rules (spec v2).

    Rules:
    - Behavior passes if G >= threshold_g AND Holm p(G) < alpha.
    - Entities additionally requires D_L8 >= threshold_d8 (0.03).
    - Excluded if ceiling flag (select best-single >= 0.97) or floor flag (< 0.65).
    - If EITHER confirmatory behavior is excluded, status can NEVER be 'not supported'.
    - H1 supported (broad) if all confirmatory behaviors pass; supported (single) if at least 1 passes.
    - Not supported if neither passes AND neither is excluded AND upper 97.5% CI of G is < threshold_g for both.
    - Order claim printed only if G passed AND S passed.
    - Always appends provisional suffix and disclosure sentence.
    """
    exclusion_text: dict[str, str] = {}
    for b, b_data in results.items():
        flags = b_data.get("flags", {})
        ls_single = b_data.get("select_best_single")
        if flags.get("floor"):
            val_str = f"{ls_single:.4f}" if ls_single is not None else "N/A"
            exclusion_text[b] = (
                f"uninformative, excluded; a null is not evidence against H1 "
                f"(select best single AUROC {val_str} < {cfg.floor_threshold:.2f})"
            )
        elif flags.get("ceiling"):
            val_str = f"{ls_single:.4f}" if ls_single is not None else "N/A"
            exclusion_text[b] = (
                f"at ceiling, excluded; a null is not evidence against H1 "
                f"(select best single AUROC {val_str} >= {cfg.ceiling_threshold:.2f})"
            )

    for b, b_data in results.items():
        g_info = b_data["primary_gap_G"]
        s_info = b_data["secondary_gap_S"]
        d8_info = b_data["D_L8"]

        holm_g = g_info.get("holm_p")
        stat_pass_g = bool(
            g_info["point_estimate"] >= cfg.threshold_g
            and holm_g is not None
            and holm_g < cfg.alpha
        )

        if b == "entities":
            stat_pass_g = bool(stat_pass_g and d8_info["point_estimate"] >= cfg.threshold_d8)

        is_excluded = b in exclusion_text
        g_info["passed"] = bool(stat_pass_g and not is_excluded)

        holm_s = s_info.get("holm_p")
        stat_pass_s = bool(
            s_info["point_estimate"] >= cfg.threshold_s
            and holm_s is not None
            and holm_s < cfg.alpha
        )
        s_info["passed"] = stat_pass_s

    # Confirmatory family evaluation
    conf_behaviors = [b for b in cfg.confirmatory_behaviors if b in results]
    n_passed = sum(1 for b in conf_behaviors if results[b]["primary_gap_G"]["passed"])
    any_conf_excluded = any(b in exclusion_text for b in conf_behaviors)

    if n_passed == len(conf_behaviors) and len(conf_behaviors) >= 2:
        h1_status = "supported"
        h1_label = "broad"
    elif n_passed >= 1:
        h1_status = "supported"
        h1_label = "single"
    else:
        # Zero passed
        # If EITHER confirmatory behavior is excluded, verdict can NEVER be "not supported"
        if any_conf_excluded:
            h1_status = "inconclusive"
            h1_label = None
        else:
            all_upper_ci_below = all(
                results[b]["primary_gap_G"]["ci_97_5"] < cfg.threshold_g
                for b in conf_behaviors
            )
            if all_upper_ci_below and len(conf_behaviors) > 0:
                h1_status = "not supported"
                h1_label = None
            else:
                h1_status = "inconclusive"
                h1_label = None

    # Order claim determination per behavior: only when G passed AND S passed
    order_claim: dict[str, str | None] = {}
    for b in results:
        g_pass = results[b]["primary_gap_G"]["passed"]
        s_pass = results[b]["secondary_gap_S"]["passed"]
        if g_pass:
            if s_pass:
                order_claim[b] = (
                    f"Order-dependent gain supported (S >= {cfg.threshold_s:.2f} and Holm p < {cfg.alpha:.2f})"
                )
            else:
                order_claim[b] = (
                    f"The gain cannot be attributed to order (S < {cfg.threshold_s:.2f} or Holm p >= {cfg.alpha:.2f})"
                )
        else:
            order_claim[b] = None

    text_parts = [
        f"H1 Status: {h1_status}" + (f" ({h1_label})" if h1_label else ""),
    ]
    for b in conf_behaviors:
        if b in exclusion_text:
            text_parts.append(f"{b}: {exclusion_text[b]}")
            continue

        g_val = results[b]["primary_gap_G"]["point_estimate"]
        g_pass = results[b]["primary_gap_G"]["passed"]
        s_val = results[b]["secondary_gap_S"]["point_estimate"]
        d8_val = results[b]["D_L8"]["point_estimate"]
        extra = f", D_L8={d8_val:+.4f}" if b == "entities" else ""

        if g_pass:
            claim_str = order_claim[b]
            text_parts.append(f"{b}: G={g_val:+.4f}{extra} (passed={g_pass}), S={s_val:+.4f} ({claim_str})")
        else:
            text_parts.append(f"{b}: G={g_val:+.4f}{extra} (passed={g_pass}), S={s_val:+.4f}")

    if "langswitch" in results:
        if "langswitch" in exclusion_text:
            text_parts.append(f"langswitch: {exclusion_text['langswitch']}")
        else:
            text_parts.append("langswitch: descriptive only")

    # Explicit flag reporting for behaviors used in the verdict
    active_flags_report: list[str] = []
    for b in results:
        b_flags = results[b].get("flags", {})
        triggered = [k for k, v in b_flags.items() if v]
        if triggered:
            active_flags_report.append(f"{b} flags: {', '.join(triggered)}")
    if active_flags_report:
        text_parts.append("Flags: " + "; ".join(active_flags_report))

    text_parts.append(cfg.provisional_suffix)
    text_parts.append(cfg.disclosure_sentence)
    verdict_text = "\n".join(text_parts)

    return {
        "h1_status": h1_status,
        "h1_label": h1_label,
        "order_claim": order_claim,
        "exclusion_text": exclusion_text,
        "text": verdict_text,
    }


def format_gap_table(data: dict[str, Any]) -> str:
    """Format human-readable plain text table for stdout reporting."""
    lines: list[str] = [
        "=" * 96,
        "                      SEQUENCE-LEVEL TEMPORAL SAE GAP REPORT (v2)",
        "=" * 96,
        f"Out Run ID: {data.get('out_run_id')} | Seed: {data.get('seed')} | Bootstrap Replicates B: {data.get('B')}",
        "",
        "Behavior Summary & Power (Test Split):",
        "-" * 96,
        f"{'Behavior':<14} {'Run ID':<18} {'Test Records':<13} {'Test Clusters':<18} {'Positives':<10} {'Negatives':<10} {'tau*':<6} {'Skip':<7}",
        "-" * 96,
    ]

    for b, b_data in data["behaviors"].items():
        flag_str = " (!)" if b_data["flags"]["skip_rate"] else ""
        lines.append(
            f"{b:<14} {b_data.get('run_id', 'N/A'):<18} {b_data['n_test_records']:<13} "
            f"{str(b_data['n_test_clusters']) + ' (' + b_data['cluster_unit'] + ')':<18} "
            f"{b_data['n_positives']:<10} {b_data['n_negatives']:<10} "
            f"{b_data['tau_star_L8']:<6} {str(b_data['skip_count']) + flag_str:<7}"
        )
    lines.append("-" * 96)
    lines.append("NOTE: entities has fewer test documents than structural; lead will judge power.")
    lines.append("")

    lines.append("Primary Gap G = D_L8 - D_L0  (K=4):")
    lines.append("-" * 96)
    lines.append(f"{'Behavior':<14} {'Point Est':<11} {'95% CI [2.5, 97.5]':<22} {'95% Lower':<11} {'Bias':<9} {'Raw p':<9} {'Holm p':<9} {'Verdict':<8}")
    lines.append("-" * 96)
    for b, b_data in data["behaviors"].items():
        g_info = b_data["primary_gap_G"]
        hp_str = f"{g_info['holm_p']:.4f}" if g_info["holm_p"] is not None else "N/A"
        raw_p_str = f"{g_info['raw_p']:<9.4f}" if g_info["raw_p"] is not None else f"{'N/A':<9}"
        verd_str = "PASS" if g_info["passed"] else ("DESCRIPTIVE" if b == "langswitch" else "FAIL")
        ci_str = f"[{g_info['ci_2_5']:+.4f}, {g_info['ci_97_5']:+.4f}]"
        lines.append(
            f"{b:<14} {g_info['point_estimate']:+10.4f} {ci_str:<22} "
            f"{g_info['ci_lower_95']:+10.4f} {g_info['bias']:+8.4f} {raw_p_str} {hp_str:<9} {verd_str:<8}"
        )
    lines.append("-" * 96)
    lines.append("")

    lines.append("Secondary Gap S = A(untied) - A(tied)  (K=4, L8):")
    lines.append("-" * 96)
    lines.append(f"{'Behavior':<14} {'Point Est':<11} {'95% CI [2.5, 97.5]':<22} {'95% Lower':<11} {'Bias':<9} {'Raw p':<9} {'Holm p':<9} {'Order Claim':<12}")
    lines.append("-" * 96)
    for b, b_data in data["behaviors"].items():
        s_info = b_data["secondary_gap_S"]
        g_pass = b_data["primary_gap_G"]["passed"]
        s_pass = s_info["passed"]
        hp_str = f"{s_info['holm_p']:.4f}" if s_info["holm_p"] is not None else "N/A"
        raw_p_str = f"{s_info['raw_p']:<9.4f}" if s_info["raw_p"] is not None else f"{'N/A':<9}"
        if g_pass:
            claim_str = "ALLOWED" if s_pass else "BLOCKED"
        else:
            claim_str = "N/A"
        ci_str = f"[{s_info['ci_2_5']:+.4f}, {s_info['ci_97_5']:+.4f}]"
        lines.append(
            f"{b:<14} {s_info['point_estimate']:+10.4f} {ci_str:<22} "
            f"{s_info['ci_lower_95']:+10.4f} {s_info['bias']:+8.4f} {raw_p_str} {hp_str:<9} {claim_str:<12}"
        )
    lines.append("-" * 96)
    lines.append("")

    lines.append("Final Hypothesis Verdict:")
    lines.append(data["verdict"]["text"])
    lines.append("=" * 96)
    return "\n".join(lines)


def analyze_metadata(
    metadata_by_behavior: dict[str, dict[str, Any]],
    out_run_id: str = "default_out_run",
    B: int = DEFAULT_B,
    seed: int = 42,
    cfg: VerdictConfig = VerdictConfig(),
    return_draws: bool = False,
) -> dict[str, Any]:
    """Execute full gap analysis from loaded test metadata dictionaries per behavior (spec v2)."""
    # Refuse to run unless BOTH structural and entities are present
    required_confirmatory = ("structural", "entities")
    missing_confirmatory = [b for b in required_confirmatory if b not in metadata_by_behavior]
    if missing_confirmatory:
        raise ValueError(
            f"Both 'structural' and 'entities' must be present for confirmatory analysis; "
            f"missing: {missing_confirmatory}. Refusing family of size one."
        )

    behavior_results: dict[str, Any] = {}
    draw_logs: dict[str, list[np.ndarray]] = {}

    for b, meta in metadata_by_behavior.items():
        scores_dict = meta.get("scores", {})
        if "L8" not in scores_dict or "L0" not in scores_dict:
            raise ValueError(
                f"Behavior '{b}' test_metadata.json must contain sweeps 'L8' and 'L0'. Found: {list(scores_dict.keys())}"
            )

        # Verify record_key alignment between L8 and L0 if dict is provided
        rec_keys_meta = meta.get("record_key")
        if isinstance(rec_keys_meta, dict):
            k8 = rec_keys_meta.get("L8")
            k0 = rec_keys_meta.get("L0")
            if k8 is not None and k0 is not None and k8 != k0:
                raise ValueError(f"record_key mismatch between L8 and L0 for behavior '{b}'")
        elif not isinstance(rec_keys_meta, list):
            raise ValueError(f"record_key must be top-level list or L8/L0 dict for behavior '{b}'")

        y = np.asarray(meta["y"], dtype=np.int64)
        clusters = np.asarray(meta["cluster"], dtype=object)

        # tau_star must exist for both L8 and L0; no silent default
        tau_star_meta = meta.get("tau_star")
        if not isinstance(tau_star_meta, dict):
            raise ValueError(f"Missing 'tau_star' in metadata for behavior '{b}'")
        if "L8" not in tau_star_meta or "L0" not in tau_star_meta:
            raise ValueError(f"tau_star missing for L8 or L0 in behavior '{b}'")
        t_star_L8 = int(tau_star_meta["L8"])
        t_star_L0 = int(tau_star_meta["L0"])

        # Validate confirmatory and probe_type metadata
        conf_meta = meta.get("confirmatory")
        if not isinstance(conf_meta, dict) or "L8" not in conf_meta or "L0" not in conf_meta:
            raise ValueError(f"Missing 'confirmatory' metadata for behavior '{b}'")

        ptype_meta = meta.get("probe_type")
        if not isinstance(ptype_meta, dict) or "L8" not in ptype_meta or "L0" not in ptype_meta:
            raise ValueError(f"Missing 'probe_type' metadata for behavior '{b}'")

        for layer, t_star in (("L8", t_star_L8), ("L0", t_star_L0)):
            pname_single = f"single_tau_{t_star}"
            is_conf = conf_meta[layer].get(pname_single)
            if is_conf is not True:
                raise ValueError(
                    f"Probe '{pname_single}' in sweep '{layer}' of behavior '{b}' has confirmatory={is_conf}; must be True."
                )
            ptype = ptype_meta[layer].get(pname_single)
            if ptype != "single":
                raise ValueError(
                    f"Probe '{pname_single}' in sweep '{layer}' of behavior '{b}' has probe_type='{ptype}'; must be 'single'."
                )

        # Select best-single calculation over single_tau_0..3 from select_aurocs (must raise if missing)
        select_aurocs = meta.get("select_aurocs", {}).get("L8", {})
        select_by_tau = meta.get("select_aurocs_by_tau", {}).get("L8", {})

        select_candidates = []
        for tau in range(CONFIRMATORY_TAU_MAX + 1):
            pname = f"single_tau_{tau}"
            if pname in select_aurocs:
                select_candidates.append(float(select_aurocs[pname]))
            elif str(tau) in select_by_tau:
                select_candidates.append(float(select_by_tau[str(tau)]))
            elif tau in select_by_tau:
                select_candidates.append(float(select_by_tau[tau]))
            else:
                raise ValueError(
                    f"Missing select_aurocs entry for tau={tau} in L8 for behavior '{b}'"
                )

        select_best_single = max(select_candidates)

        # Validate converged and c_at_edge
        conv_meta = meta.get("converged")
        edge_meta = meta.get("c_at_edge")
        if conv_meta is None or "L8" not in conv_meta or "L0" not in conv_meta:
            raise ValueError(f"Missing 'converged' flags for behavior '{b}'")
        if edge_meta is None or "L8" not in edge_meta or "L0" not in edge_meta:
            raise ValueError(f"Missing 'c_at_edge' flags for behavior '{b}'")

        b_res = bootstrap_gap_single_behavior(
            y=y,
            clusters=clusters,
            scores_L8=scores_dict["L8"],
            scores_L0=scores_dict["L0"],
            tau_star_L8=t_star_L8,
            tau_star_L0=t_star_L0,
            behavior=b,
            B=B,
            seed=seed,
            return_draws=return_draws,
            confirmatory_flags=conf_meta,
            probe_types=ptype_meta,
            select_best_single=select_best_single,
            converged_flags=conv_meta,
            c_at_edge_flags=edge_meta,
            cfg=cfg,
        )
        b_res["run_id"] = meta.get("run_id", b)
        if return_draws and "draw_log" in b_res:
            draw_logs[b] = b_res.pop("draw_log")

        behavior_results[b] = b_res

    # Holm step-down across confirmatory family {structural, entities} (exactly size 2)
    conf_family = ["structural", "entities"]
    raw_p_G_list = [behavior_results[b]["primary_gap_G"]["raw_p"] for b in conf_family]
    holm_p_G_list = holm_step_down(raw_p_G_list)
    for b, hp in zip(conf_family, holm_p_G_list):
        behavior_results[b]["primary_gap_G"]["holm_p"] = hp

    raw_p_S_list = [behavior_results[b]["secondary_gap_S"]["raw_p"] for b in conf_family]
    holm_p_S_list = holm_step_down(raw_p_S_list)
    for b, hp in zip(conf_family, holm_p_S_list):
        behavior_results[b]["secondary_gap_S"]["holm_p"] = hp

    # Langswitch is never in a family
    if "langswitch" in behavior_results:
        behavior_results["langswitch"]["primary_gap_G"]["holm_p"] = None
        behavior_results["langswitch"]["secondary_gap_S"]["holm_p"] = None

    # Compute verdict
    verdict_info = verdict(behavior_results, cfg=cfg)

    output = {
        "out_run_id": out_run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "B": int(B),
        "behaviors": behavior_results,
        "verdict": verdict_info,
    }
    table_str = format_gap_table(output)
    output["table"] = table_str
    if return_draws:
        output["draw_logs"] = draw_logs
    return output


def analyze_gap(
    run_ids: dict[str, str],
    out_run_id: str,
    runs_dir: str | Path | None = None,
    B: int = DEFAULT_B,
    seed: int = 42,
    cfg: VerdictConfig = VerdictConfig(),
    print_table: bool = True,
    return_draws: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end gap analysis from per-behavior run_ids (spec v2)."""
    if not run_ids:
        raise ValueError("run_ids mapping cannot be empty.")

    # out_run_id must not equal any input run_id
    if out_run_id in run_ids.values():
        raise ValueError(
            f"out_run_id '{out_run_id}' cannot equal any input run_id in {list(run_ids.values())}"
        )

    target_out_dir = resolve_run_dir(out_run_id, runs_dir=runs_dir)
    target_out_dir.mkdir(parents=True, exist_ok=True)
    gap_json_path = target_out_dir / "gap.json"

    # Refuse to overwrite existing gap.json
    if gap_json_path.exists():
        raise FileExistsError(f"gap.json already exists at {gap_json_path}; refusing to overwrite.")

    metadata_by_behavior: dict[str, dict[str, Any]] = {}

    for b, r_id in run_ids.items():
        r_dir = resolve_run_dir(r_id, runs_dir=runs_dir)
        ledger_path = r_dir / "TEST_READ"

        # Refuse if missing or in-progress
        if not check_ledger_completed(ledger_path):
            raise RuntimeError(
                f"Ledger line 'TEST_READ completed' missing or in-progress for behavior '{b}' "
                f"in run_id '{r_id}' at {ledger_path}. Refusing to execute gap analysis."
            )

        meta_path = r_dir / "test_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"test_metadata.json missing at {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        metadata_by_behavior[b] = meta

    results = analyze_metadata(
        metadata_by_behavior=metadata_by_behavior,
        out_run_id=out_run_id,
        B=B,
        seed=seed,
        cfg=cfg,
        return_draws=return_draws,
    )

    # Atomic write to runs/<out_run_id>/gap.json
    tmp_gap_json = target_out_dir / "gap.json.tmp"
    with open(tmp_gap_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    tmp_gap_json.replace(gap_json_path)

    if print_table:
        print(results["table"])

    return results


def main() -> None:
    """CLI entrypoint for running gap analysis across per-behavior runs."""
    parser = argparse.ArgumentParser(description="Compute sequence-level temporal gap and hypothesis verdicts (v2).")
    parser.add_argument("--out-run-id", type=str, required=True, help="Required output run ID under runs/<out_run_id>")
    parser.add_argument("--entities", type=str, default=None, help="Run ID for entities behavior")
    parser.add_argument("--structural", type=str, default=None, help="Run ID for structural behavior")
    parser.add_argument("--langswitch", type=str, default=None, help="Run ID for langswitch behavior")
    parser.add_argument("--runs-dir", type=str, default=None, help="Optional runs root directory override")
    parser.add_argument("--B", type=int, default=DEFAULT_B, help=f"Bootstrap replicates (default: {DEFAULT_B})")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for cluster bootstrap")
    parser.add_argument("--no-print", action="store_true", help="Suppress printing table to stdout")
    args = parser.parse_args()

    run_ids: dict[str, str] = {}
    if args.entities:
        run_ids["entities"] = args.entities
    if args.structural:
        run_ids["structural"] = args.structural
    if args.langswitch:
        run_ids["langswitch"] = args.langswitch

    if not run_ids:
        parser.error("At least one behavior run ID must be provided (--entities, --structural, --langswitch)")

    analyze_gap(
        run_ids=run_ids,
        out_run_id=args.out_run_id,
        runs_dir=args.runs_dir,
        B=args.B,
        seed=args.seed,
        print_table=not args.no_print,
    )


if __name__ == "__main__":
    main()
