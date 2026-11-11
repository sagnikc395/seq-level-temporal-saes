"""Descriptive reader for the persistence control (spec v2).

Reads persistence test_metadata.json, runs cluster bootstrap for primary D_L8 and
D8-D0 contrast on identical cluster draws, computes descriptive statistics,
and generates runs/<out_run_id>/control.json.

Pure function final_status(gap_json, control_json) determines final status
against confirmatory gap results without leaking PASS/FAIL or raw p-values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from stsae.measure import gap
from stsae.measure.extract import compute_file_sha256, get_git_info


def validate_no_leak_or_verdict_strings(obj: Any) -> None:
    """Ensure no key named raw_p, holm_p, passed at any depth, and no string containing PASS or FAIL."""
    forbidden_keys = {"raw_p", "holm_p", "passed"}
    forbidden_substrings = ("PASS", "FAIL")

    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in forbidden_keys:
                raise ValueError(f"Forbidden key '{k}' found in control output.")
            validate_no_leak_or_verdict_strings(v)
    elif isinstance(obj, list):
        for item in obj:
            validate_no_leak_or_verdict_strings(item)
    elif isinstance(obj, str):
        for sub in forbidden_substrings:
            if sub in obj:
                raise ValueError(f"Forbidden substring '{sub}' found in string value '{obj}'.")


def require_strict_int(value: Any, name: str) -> int:
    """Return value unchanged if it is a real int (not bool, not float, not str); else raise ValueError."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an int (not bool or float), got {value!r} ({type(value).__name__})")
    return value


def _validate_gap_side(gap_json: dict[str, Any], freeze_id: str) -> None:
    """Validate gap_json schema and freeze_id alignment fail-closed.

    Pure function called before the one-shot CONTROL_READ ledger write,
    and called inside final_status for defense in depth.
    """
    if gap_json is None or not isinstance(gap_json, dict):
        raise ValueError("gap_json is required and must be a dictionary.")

    # 1. Check B >= MIN_B
    if "B" not in gap_json or gap_json["B"] is None:
        raise ValueError("gap_json missing 'B'")
    gap_b = require_strict_int(gap_json["B"], "gap_json['B']")
    if gap_b < gap.MIN_B:
        raise ValueError(f"gap_json B={gap_b} is less than MIN_B={gap.MIN_B}")

    # 2. Check h1_status
    gap_h1_status = gap_json.get("verdict", {}).get("h1_status")
    if gap_h1_status is None:
        gap_h1_status = gap_json.get("h1_status")
    if gap_h1_status is None or not str(gap_h1_status).strip():
        raise ValueError("gap_json missing required 'h1_status'")

    # 3. Check behaviors dictionary
    behaviors = gap_json.get("behaviors", {})
    if not isinstance(behaviors, dict) or not behaviors:
        raise ValueError("gap_json missing 'behaviors' dictionary.")

    for req_b in ("structural", "entities"):
        if req_b not in behaviors:
            raise ValueError(f"gap_json['behaviors'] missing required behavior '{req_b}'")

    for b, b_data in behaviors.items():
        if not isinstance(b_data, dict):
            raise ValueError(f"Behavior '{b}' entry must be a dictionary in gap_json.")
        b_run_id = str(b_data.get("run_id", ""))
        expected_b_run_id = f"s1-{b}-{freeze_id}"
        if b_run_id != expected_b_run_id:
            raise ValueError(
                f"Behavior '{b}' run_id '{b_run_id}' does not match expected '{expected_b_run_id}'"
            )

    # 4. Check boolean passed in primary_gap_G for both behaviors
    for b in ("structural", "entities"):
        b_gap_data = behaviors[b]
        prim_gap = b_gap_data.get("primary_gap_G")
        if not isinstance(prim_gap, dict) or "passed" not in prim_gap or not isinstance(prim_gap["passed"], bool):
            raise ValueError(
                f"gap_json missing boolean 'passed' in primary_gap_G for behavior '{b}'"
            )


def _raise_existing_ledger(path: Path) -> None:
    """Read existing CONTROL_READ ledger and raise FileExistsError naming out_run_id and crash status."""
    prev_out = ""
    prev_status = ""
    prev_exc = ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            prev = json.load(f)
            prev_out = prev.get("out_run_id", "")
            prev_status = prev.get("status", "")
            prev_exc = prev.get("exception", "")
    except Exception:
        pass
    out_info = f" by out_run_id='{prev_out}'" if prev_out else ""
    crash_info = f"; previous attempt crashed with {prev_exc}" if prev_status == "crashed" else ""
    raise FileExistsError(
        f"CONTROL_READ already exists at {path}{out_info}{crash_info}; "
        f"persistence control evaluation is one-shot per persistence run."
    )


def final_status(
    gap_json: dict[str, Any],
    control_json: dict[str, Any],
    cfg: gap.VerdictConfig = gap.VerdictConfig(),
) -> dict[str, Any]:
    """Pure tested final status evaluation against confirmatory gap results.

    Matched statistics:
    - structural: control D_L8
    - entities: control G from entities-labelled call (D8 - D0)

    First match wins per behavior:
    1. uninformative if control flags.floor or flags.ceiling (verdict stays provisional)
    2. downgrade ("not distinguishable from persistence") if M_b point >= cfg.threshold_g
    3. null if M_b ci_97_5 < cfg.threshold_g
    4. otherwise provisional
    """
    if control_json is None or not isinstance(control_json, dict):
        raise ValueError("control_json is required for final_status evaluation.")

    # 1. Validation of persistence run_id and freeze_id alignment
    persistence_run_id = str(control_json.get("run_id", ""))
    prefix = "s1-persistence-"
    if not persistence_run_id.startswith(prefix):
        raise ValueError(f"Persistence run_id '{persistence_run_id}' must start with '{prefix}'")

    freeze_id = persistence_run_id[len(prefix):].strip()
    if not freeze_id:
        raise ValueError(f"Missing freeze_id suffix in persistence run_id '{persistence_run_id}'")

    # A1: Run pure gap-side validation
    _validate_gap_side(gap_json, freeze_id)

    # Validate B and seed in control_json
    if "B" not in control_json or control_json["B"] is None:
        raise ValueError("control_json missing 'B'")
    ctrl_b = require_strict_int(control_json["B"], "control_json['B']")
    if ctrl_b < gap.MIN_B:
        raise ValueError(f"control_json B={ctrl_b} is less than MIN_B={gap.MIN_B}")

    if "seed" not in control_json or control_json["seed"] is None:
        raise ValueError("control_json missing 'seed'")

    # A1: Require control_json['flags'] dict with bool floor and ceiling; recompute and verify
    if "flags" not in control_json or not isinstance(control_json["flags"], dict):
        raise ValueError("control_json['flags'] must be a dictionary.")
    ctrl_flags = control_json["flags"]
    if "floor" not in ctrl_flags or not isinstance(ctrl_flags["floor"], bool):
        raise ValueError("control_json['flags']['floor'] must be a boolean.")
    if "ceiling" not in ctrl_flags or not isinstance(ctrl_flags["ceiling"], bool):
        raise ValueError("control_json['flags']['ceiling'] must be a boolean.")

    if "select_best_single" not in control_json or control_json["select_best_single"] is None:
        raise ValueError("control_json missing 'select_best_single'")
    sel_best = control_json["select_best_single"]
    if not isinstance(sel_best, (int, float, np.floating)) or not np.isfinite(float(sel_best)):
        raise ValueError(f"control_json['select_best_single'] must be a finite float, got {sel_best}")
    sel_best_val = float(sel_best)

    # Exact comparison operators copied from gap.py lines 460-461:
    recomputed_ceiling = bool(sel_best_val >= cfg.ceiling_threshold)
    recomputed_floor = bool(sel_best_val < cfg.floor_threshold)

    if ctrl_flags["ceiling"] != recomputed_ceiling:
        raise ValueError(
            f"Stored ceiling flag ({ctrl_flags['ceiling']}) disagrees with recomputed ceiling "
            f"({recomputed_ceiling}) for select_best_single={sel_best_val} and ceiling_threshold={cfg.ceiling_threshold}"
        )
    if ctrl_flags["floor"] != recomputed_floor:
        raise ValueError(
            f"Stored floor flag ({ctrl_flags['floor']}) disagrees with recomputed floor "
            f"({recomputed_floor}) for select_best_single={sel_best_val} and floor_threshold={cfg.floor_threshold}"
        )

    is_uninformative = bool(ctrl_flags["floor"] or ctrl_flags["ceiling"])

    # A2: Validate finiteness of point, ci_2_5, ci_97_5 for D_L8, D8_minus_D0, and S
    for stat_name in ("D_L8", "D8_minus_D0", "S"):
        if stat_name not in control_json or not isinstance(control_json[stat_name], dict):
            raise ValueError(f"control_json missing dictionary for '{stat_name}'")
        s_dict = control_json[stat_name]
        for field in ("point", "ci_2_5", "ci_97_5"):
            if field not in s_dict or s_dict[field] is None:
                raise ValueError(f"'{stat_name}' missing field '{field}'")
            val = s_dict[field]
            if not isinstance(val, (int, float, np.floating)) or not np.isfinite(float(val)):
                raise ValueError(f"'{stat_name}' field '{field}' must be a finite float, got {val}")

    # Evaluate per-behavior matched statistics
    matched_stats = {
        "structural": ("D_L8", control_json["D_L8"]),
        "entities": ("D8-D0", control_json["D8_minus_D0"]),
    }

    behaviors = gap_json.get("behaviors", {})
    per_behavior: dict[str, dict[str, Any]] = {}
    for b in ("structural", "entities"):
        stat_name, stat_data = matched_stats[b]
        pt = float(stat_data["point"])
        ci_2_5 = float(stat_data["ci_2_5"])
        ci_97_5 = float(stat_data["ci_97_5"])

        # A6: Use cfg.threshold_g instead of hardcoded 0.03
        if is_uninformative:
            status = "uninformative"
        elif pt >= cfg.threshold_g:
            status = "downgrade"
        elif ci_97_5 < cfg.threshold_g:
            status = "null"
        else:
            status = "provisional"

        # A5: Read each behavior's own H1 pass boolean from gap_json['behaviors'][b]['primary_gap_G']['passed']
        b_gap_data = behaviors[b]
        prim_gap = b_gap_data.get("primary_gap_G", {})
        gap_passed = bool(prim_gap.get("passed"))
        win_kept = bool(gap_passed and (status != "downgrade"))

        per_behavior[b] = {
            "status": status,
            "statistic": stat_name,
            "point": pt,
            "ci_2_5": ci_2_5,
            "ci_97_5": ci_97_5,
            "win_kept": win_kept,
        }

    # 4. Order claims blocked check
    s_ci_97_5 = float(control_json["S"]["ci_97_5"])
    order_claims_blocked = bool(s_ci_97_5 >= cfg.threshold_s)

    # A3: Require gap_json h1_status
    gap_h1_status = gap_json.get("verdict", {}).get("h1_status")
    if gap_h1_status is None:
        gap_h1_status = gap_json.get("h1_status")

    # A5 & D1 & C1: Sentence reconstruction from behaviors that WON in gap.json only
    winning_behaviors = [
        b for b in ("structural", "entities")
        if behaviors[b]["primary_gap_G"]["passed"]
    ]

    if not winning_behaviors:
        sentence = "No confirmatory behavior won in gap analysis; verdict remains provisional."
    else:
        downgraded = [b for b in winning_behaviors if per_behavior[b]["status"] == "downgrade"]
        if downgraded:
            down_str = ", ".join(downgraded)
            kept = [b for b in winning_behaviors if per_behavior[b]["win_kept"]]
            if kept:
                kept_str = ", ".join(kept)
                sentence = f"Not distinguishable from persistence for: {down_str}; {kept_str} win kept."
            else:
                sentence = f"Not distinguishable from persistence for: {down_str}; confirmatory verdict downgraded."
        elif all(per_behavior[b]["status"] == "null" for b in winning_behaviors):
            # C1 & C2: Finalized requires clean quality flags: unconverged, c_at_edge, skip_rate
            quality_flags = ["unconverged", "c_at_edge", "skip_rate"]
            active_quality = [f for f in quality_flags if ctrl_flags.get(f)]
            if active_quality:
                sentence = (
                    f"Persistence control null but quality flags set ({', '.join(active_quality)}); "
                    f"verdict remains provisional."
                )
            else:
                sentence = "Persistence control is null; confirmatory verdict is finalized."
        elif any(per_behavior[b]["status"] == "uninformative" for b in winning_behaviors):
            sentence = "Persistence control is uninformative; verdict remains provisional."
        else:
            sentence = "Persistence control is inconclusive; verdict remains provisional."

    result = {
        "per_behavior": per_behavior,
        "D_L8": control_json["D_L8"],
        "D8_minus_D0": control_json["D8_minus_D0"],
        "S": control_json["S"],
        "order_claims_blocked": order_claims_blocked,
        "gap_h1_status": gap_h1_status,
        "sentence": sentence,
    }
    validate_no_leak_or_verdict_strings(result)
    return result


def run_persistence_control_report(
    run_id: str,
    out_run_id: str,
    gap_run_id: str | None = None,
    freeze_path: str | Path | None = None,
    runs_dir: str | Path | None = None,
    cfg: gap.VerdictConfig = gap.VerdictConfig(),
) -> dict[str, Any]:
    """Execute control report for persistence run and write control.json."""
    # Prompt 30 Part 3: gap_run_id is required; raise before anything (and before the CONTROL_READ ledger)
    if gap_run_id is None or not str(gap_run_id).strip():
        raise ValueError(
            "gap_run_id is required (non-empty); the control report is never read without the gap.json it is compared to."
        )
    repo_root = gap.find_repo_root()

    # C2: Read freeze file (default configs/stage1/FREEZE.yaml, must exist)
    if freeze_path is None:
        freeze_file = repo_root / "configs" / "stage1" / "FREEZE.yaml"
    else:
        freeze_file = Path(freeze_path)

    if not freeze_file.exists():
        raise FileNotFoundError(f"FREEZE file not found at {freeze_file}")

    with open(freeze_file, "r", encoding="utf-8") as f:
        freeze = yaml.safe_load(f)
    if not isinstance(freeze, dict):
        raise ValueError(f"Freeze file at {freeze_file} must be a YAML mapping.")

    # C3: Freeze ID match
    freeze_id = freeze.get("freeze_id")
    if not freeze_id:
        raise ValueError(f"Missing 'freeze_id' in freeze file {freeze_file}")

    expected_run_id = f"s1-persistence-{freeze_id}"
    if run_id != expected_run_id:
        raise ValueError(
            f"run_id '{run_id}' does not match freeze_id '{freeze_id}' (expected '{expected_run_id}')"
        )

    # C2: Read bootstrap_B and bootstrap_seed from freeze
    if "bootstrap_B" not in freeze or freeze["bootstrap_B"] is None:
        raise ValueError(f"Missing 'bootstrap_B' in freeze file {freeze_file}")
    if "bootstrap_seed" not in freeze or freeze["bootstrap_seed"] is None:
        raise ValueError(f"Missing 'bootstrap_seed' in freeze file {freeze_file}")

    B = require_strict_int(freeze["bootstrap_B"], "freeze bootstrap_B")
    seed = require_strict_int(freeze["bootstrap_seed"], "freeze bootstrap_seed")
    if B < gap.MIN_B:
        raise ValueError(f"Freeze bootstrap_B={B} is below minimum allowed MIN_B={gap.MIN_B}")

    # Validate input run directory
    in_run_dir = gap.resolve_run_dir(run_id, runs_dir=runs_dir)
    ledger_path = in_run_dir / "TEST_READ"
    if not gap.check_ledger_completed(ledger_path):
        raise ValueError(
            f"TEST_READ ledger missing or incomplete in run '{run_id}' at {ledger_path}"
        )

    out_run_dir = gap.resolve_run_dir(out_run_id, runs_dir=runs_dir)
    control_json_path = out_run_dir / "control.json"
    if control_json_path.exists():
        raise FileExistsError(
            f"control.json already exists at {control_json_path}; refusing to overwrite."
        )

    # D1: Dataset file check and SHA256 validation
    dataset_path = repo_root / "data" / "behaviors" / "persistence_v3.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Persistence dataset not found at {dataset_path}")
    sha_dataset = compute_file_sha256(dataset_path)

    exp_shas = freeze.get("expected_dataset_sha256", {})
    if isinstance(exp_shas, dict) and "persistence" in exp_shas and exp_shas["persistence"] is not None:
        exp_p_sha = exp_shas["persistence"]
        if sha_dataset != exp_p_sha:
            raise ValueError(
                f"Persistence dataset SHA256 mismatch: computed {sha_dataset}, freeze expected {exp_p_sha}"
            )
        dataset_sha_checked = True
    else:
        dataset_sha_checked = False

    meta_path = in_run_dir / "test_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing test_metadata.json in run '{run_id}' at {meta_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    meta_run_id = meta.get("run_id")
    if meta_run_id != run_id:
        raise ValueError(
            f"Metadata run_id mismatch: file has '{meta_run_id}', CLI requested '{run_id}'"
        )

    y = np.asarray(meta["y"], dtype=np.int64)

    # D2: Record keys validation
    rec_keys = meta.get("record_key")
    if isinstance(rec_keys, dict):
        if "L8" not in rec_keys or "L0" not in rec_keys:
            raise ValueError("test_metadata.json 'record_key' dictionary must contain both 'L8' and 'L0'")
        k8 = rec_keys["L8"]
        k0 = rec_keys["L0"]
        if not isinstance(k8, list) or not isinstance(k0, list):
            raise ValueError("'record_key' L8 and L0 must both be lists")
        if k8 != k0:
            raise ValueError("record_key mismatch between L8 and L0")
        key_list = k8
    elif isinstance(rec_keys, list):
        key_list = rec_keys
    else:
        raise ValueError("record_key must be a list or a dictionary with 'L8' and 'L0'")
    if len(key_list) != len(y):
        raise ValueError(f"record_key length ({len(key_list)}) does not match y length ({len(y)})")

    pattern = re.compile(r"^persistence_v3:(\d+):([01])$")
    seen_keys = set()
    pair_id_counts: dict[str, int] = {}

    for idx, rk in enumerate(key_list):
        if not isinstance(rk, str):
            raise ValueError(f"record_key at index {idx} must be a string, got {type(rk)}")
        m = pattern.match(rk)
        if not m:
            raise ValueError(f"record_key '{rk}' at index {idx} does not match '^persistence_v3:(\\d+):([01])$'")
        pid_str, lab_str = m.group(1), m.group(2)
        expected_y = int(lab_str)
        if expected_y != int(y[idx]):
            raise ValueError(
                f"record_key '{rk}' label suffix {expected_y} does not match y[{idx}]={y[idx]}"
            )
        if rk in seen_keys:
            raise ValueError(f"Duplicate record_key '{rk}' at index {idx}")
        seen_keys.add(rk)
        pair_id_counts[pid_str] = pair_id_counts.get(pid_str, 0) + 1

    for pid, count in pair_id_counts.items():
        if count != 2:
            raise ValueError(f"Pair ID '{pid}' from record_key does not appear exactly twice (count={count})")

    # B1: Cluster by pair instead of meta['cluster']
    if "pair" not in meta:
        raise ValueError("Missing 'pair' in metadata")
    pairs_list = meta["pair"]
    if len(pairs_list) != len(y):
        raise ValueError(f"Length of 'pair' ({len(pairs_list)}) does not match length of y ({len(y)})")

    clusters = np.asarray(pairs_list, dtype=object)

    unique_pairs, pair_counts = np.unique(clusters, return_counts=True)
    if not np.all(pair_counts == 2):
        bad_pairs = unique_pairs[pair_counts != 2]
        raise ValueError(f"Every pair in persistence must occur exactly twice. Bad pairs: {bad_pairs[:5]}")

    pair_to_labels: dict[Any, set[int]] = {}
    for p_val, y_val in zip(clusters, y):
        pair_to_labels.setdefault(p_val, set()).add(int(y_val))

    for p_val, labs in pair_to_labels.items():
        if labs != {0, 1}:
            raise ValueError(f"Pair '{p_val}' does not have labels {{0, 1}}, got {labs}")

    # Prompt 25 Part B1: Require partition of records by meta['pair'] equals partition by record_key pair_id
    rk_partition_map: dict[str, set[int]] = {}
    for idx, rk in enumerate(key_list):
        m = pattern.match(rk)
        if m:
            rk_partition_map.setdefault(m.group(1), set()).add(idx)
    partition_rk = {frozenset(s) for s in rk_partition_map.values()}

    meta_pair_partition_map: dict[Any, set[int]] = {}
    for idx, p_val in enumerate(pairs_list):
        meta_pair_partition_map.setdefault(p_val, set()).add(idx)
    partition_meta_pair = {frozenset(s) for s in meta_pair_partition_map.values()}

    if partition_meta_pair != partition_rk:
        raise ValueError(
            "Partition of records by meta['pair'] does not match partition by record_key pair_id"
        )

    # Build bootstrap arguments from test_metadata.json
    scores_dict = meta.get("scores", {})
    if "L8" not in scores_dict or "L0" not in scores_dict:
        raise ValueError(
            f"test_metadata.json must contain sweeps 'L8' and 'L0'. Found: {list(scores_dict.keys())}"
        )

    tau_star_meta = meta.get("tau_star")
    if not isinstance(tau_star_meta, dict):
        raise ValueError("Missing 'tau_star' in metadata")
    if "L8" not in tau_star_meta or "L0" not in tau_star_meta:
        raise ValueError("tau_star missing for L8 or L0")
    t_star_L8 = int(tau_star_meta["L8"])
    t_star_L0 = int(tau_star_meta["L0"])

    conf_meta = meta.get("confirmatory")
    if not isinstance(conf_meta, dict) or "L8" not in conf_meta or "L0" not in conf_meta:
        raise ValueError("Missing 'confirmatory' metadata")

    ptype_meta = meta.get("probe_type")
    if not isinstance(ptype_meta, dict) or "L8" not in ptype_meta or "L0" not in ptype_meta:
        raise ValueError("Missing 'probe_type' metadata")

    for layer, t_star in (("L8", t_star_L8), ("L0", t_star_L0)):
        pname_single = f"single_tau_{t_star}"
        is_conf = conf_meta[layer].get(pname_single)
        if is_conf is not True:
            raise ValueError(
                f"Probe '{pname_single}' in sweep '{layer}' has confirmatory={is_conf}; must be True."
            )
        ptype = ptype_meta[layer].get(pname_single)
        if ptype != "single":
            raise ValueError(
                f"Probe '{pname_single}' in sweep '{layer}' has probe_type='{ptype}'; must be 'single'."
            )

    # D4: Compute select_best_single from SELECT metadata only
    select_aurocs = meta.get("select_aurocs", {}).get("L8", {})
    select_by_tau = meta.get("select_aurocs_by_tau", {}).get("L8", {})
    if not select_aurocs and not select_by_tau:
        raise ValueError("select_aurocs and select_aurocs_by_tau missing in L8 metadata")

    select_candidates = []
    for tau in range(gap.CONFIRMATORY_TAU_MAX + 1):
        pname = f"single_tau_{tau}"
        if pname in select_aurocs:
            select_candidates.append(float(select_aurocs[pname]))
        elif str(tau) in select_by_tau:
            select_candidates.append(float(select_by_tau[str(tau)]))
        elif tau in select_by_tau:
            select_candidates.append(float(select_by_tau[tau]))
        else:
            raise ValueError(f"Missing select_aurocs entry for tau={tau} in L8")

    select_best_single = max(select_candidates)

    conv_meta = meta.get("converged")
    edge_meta = meta.get("c_at_edge")
    if conv_meta is None or "L8" not in conv_meta or "L0" not in conv_meta:
        raise ValueError("Missing 'converged' flags")
    if edge_meta is None or "L8" not in edge_meta or "L0" not in edge_meta:
        raise ValueError("Missing 'c_at_edge' flags")

    sha_metadata = compute_file_sha256(meta_path)
    git_head, _ = get_git_info(repo_root)

    # Prompt 25 Part A1: Resolve, load, and validate gap_json BEFORE ledger write
    sha_gap = None
    gap_json = None
    if gap_run_id is not None:
        gap_dir = gap.resolve_run_dir(gap_run_id, runs_dir=runs_dir)
        gap_file = gap_dir / "gap.json"
        if not gap_file.exists():
            raise FileNotFoundError(f"gap.json not found in run '{gap_run_id}' at {gap_file}")
        sha_gap = compute_file_sha256(gap_file)
        with open(gap_file, "r", encoding="utf-8") as f:
            gap_json = json.load(f)
        _validate_gap_side(gap_json, freeze_id)

        # Prompt 28 Part A2: Check gap_json seed and B equal freeze bootstrap_seed and bootstrap_B
        if "seed" not in gap_json or gap_json["seed"] is None:
            raise ValueError(f"gap.json at {gap_file} missing required key 'seed'")
        if "B" not in gap_json or gap_json["B"] is None:
            raise ValueError(f"gap.json at {gap_file} missing required key 'B'")

        gap_seed = require_strict_int(gap_json["seed"], "gap_json['seed']")
        gap_b = require_strict_int(gap_json["B"], "gap_json['B']")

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

    # Prompt 25 Part A2: Exclusive atomic creation with open(path, "x")
    control_read_path = in_run_dir / "CONTROL_READ"
    if control_read_path.exists():
        _raise_existing_ledger(control_read_path)

    try:
        with open(control_read_path, "x", encoding="utf-8") as f:
            json.dump(
                {
                    "out_run_id": out_run_id,
                    "seed": seed,
                    "B": B,
                    "utc_time": datetime.now(timezone.utc).isoformat(),
                    "git_head": git_head,
                    "status": "in_progress",
                },
                f,
                indent=2,
            )
    except FileExistsError:
        _raise_existing_ledger(control_read_path)

    # Prompt 25 Part A3: Wrap post-ledger work
    try:
        # B2: Call bootstrap_gap_single_behavior on pair clusters twice on same B and seed
        res_persistence = gap.bootstrap_gap_single_behavior(
            y=y,
            clusters=clusters,
            scores_L8=scores_dict["L8"],
            scores_L0=scores_dict["L0"],
            tau_star_L8=t_star_L8,
            tau_star_L0=t_star_L0,
            behavior="persistence",
            B=B,
            seed=seed,
            confirmatory_flags=conf_meta,
            probe_types=ptype_meta,
            select_best_single=select_best_single,
            converged_flags=conv_meta,
            c_at_edge_flags=edge_meta,
            cfg=cfg,
        )

        res_entities = gap.bootstrap_gap_single_behavior(
            y=y,
            clusters=clusters,
            scores_L8=scores_dict["L8"],
            scores_L0=scores_dict["L0"],
            tau_star_L8=t_star_L8,
            tau_star_L0=t_star_L0,
            behavior="entities",
            B=B,
            seed=seed,
            confirmatory_flags=conf_meta,
            probe_types=ptype_meta,
            select_best_single=select_best_single,
            converged_flags=conv_meta,
            c_at_edge_flags=edge_meta,
            cfg=cfg,
        )

        # Build whitelisted control.json dictionary (no raw_p, holm_p, passed, PASS, FAIL)
        d_l8 = {
            "point": float(res_persistence["D_L8"]["point_estimate"]),
            "ci_2_5": float(res_persistence["D_L8"]["ci_2_5"]),
            "ci_97_5": float(res_persistence["D_L8"]["ci_97_5"]),
        }
        d_l0 = {
            "point": float(res_persistence["D_L0"]["point_estimate"]),
            "ci_2_5": float(res_persistence["D_L0"]["ci_2_5"]),
            "ci_97_5": float(res_persistence["D_L0"]["ci_97_5"]),
            "note": str(res_persistence["D_L0"]["note"]),
        }
        d8_minus_d0 = {
            "point": float(res_entities["primary_gap_G"]["point_estimate"]),
            "ci_2_5": float(res_entities["primary_gap_G"]["ci_2_5"]),
            "ci_97_5": float(res_entities["primary_gap_G"]["ci_97_5"]),
        }
        s_stat = {
            "point": float(res_persistence["secondary_gap_S"]["point_estimate"]),
            "ci_2_5": float(res_persistence["secondary_gap_S"]["ci_2_5"]),
            "ci_97_5": float(res_persistence["secondary_gap_S"]["ci_97_5"]),
        }

        csamedoc = res_persistence.get("descriptive", {}).get("control_samedoc_K_4")
        control_samedoc = {
            "point": float(csamedoc["point_estimate"]),
            "ci_2_5": float(csamedoc["ci_2_5"]),
            "ci_97_5": float(csamedoc["ci_97_5"]),
        } if csamedoc is not None else None

        # D3: Export bias_G_entities from res_entities['flags']['bias_G']
        flags_dict = {
            "floor": bool(res_persistence["flags"]["floor"]),
            "ceiling": bool(res_persistence["flags"]["ceiling"]),
            "uninformative": bool(res_persistence["flags"]["floor"] or res_persistence["flags"]["ceiling"]),
            "bias_G": bool(res_persistence["flags"]["bias_G"]),
            "bias_G_entities": bool(res_entities["flags"]["bias_G"]),
            "bias_S": bool(res_persistence["flags"]["bias_S"]),
            "skip_rate": bool(res_persistence["flags"]["skip_rate"]),
            "unconverged": bool(res_persistence["flags"]["unconverged"]),
            "c_at_edge": bool(res_persistence["flags"]["c_at_edge"]),
        }

        # B3: cluster_unit = "pair"
        control_out: dict[str, Any] = {
            "run_id": run_id,
            "out_run_id": out_run_id,
            "behavior": "persistence",
            "cluster_unit": "pair",
            "n_test_records": int(res_persistence["n_test_records"]),
            "n_test_clusters": int(res_persistence["n_test_clusters"]),
            "n_positives": int(res_persistence["n_positives"]),
            "n_negatives": int(res_persistence["n_negatives"]),
            "tau_star_L8": t_star_L8,
            "tau_star_L0": t_star_L0,
            "select_best_single": float(select_best_single),
            "select_best_single_note": "Computed from select_aurocs (or select_aurocs_by_tau) in L8 metadata only; test AUROC is never read for ceiling/floor flags.",
            "B": int(B),
            "seed": int(seed),
            "git_head": git_head,
            "dataset_sha_checked_against_freeze": dataset_sha_checked,
            "sha256": {
                "test_metadata": sha_metadata,
                "dataset": sha_dataset,
                "gap_json": sha_gap,
            },
            "flags": flags_dict,
            "D_L8": d_l8,
            "D_L0": d_l0,
            "D8_minus_D0": d8_minus_d0,
            "S": s_stat,
            "control_samedoc": control_samedoc,
            "final_status": None,
        }

        if gap_json is not None:
            fs = final_status(gap_json, control_out, cfg=cfg)
            control_out["final_status"] = fs

        # Strict recursive check for leaks
        validate_no_leak_or_verdict_strings(control_out)

        out_run_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = out_run_dir / "control.json.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(control_out, f, indent=2)
        tmp_path.replace(control_json_path)

        # Mark ledger completed
        ledger_tmp = in_run_dir / "CONTROL_READ.tmp"
        with open(ledger_tmp, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "out_run_id": out_run_id,
                    "seed": seed,
                    "B": B,
                    "utc_time": datetime.now(timezone.utc).isoformat(),
                    "git_head": git_head,
                    "status": "completed",
                },
                f,
                indent=2,
            )
        ledger_tmp.replace(control_read_path)

    except Exception as exc:
        ledger_tmp = in_run_dir / "CONTROL_READ.tmp"
        with open(ledger_tmp, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "out_run_id": out_run_id,
                    "seed": seed,
                    "B": B,
                    "utc_time": datetime.now(timezone.utc).isoformat(),
                    "git_head": git_head,
                    "status": "crashed",
                    "exception": type(exc).__name__,
                },
                f,
                indent=2,
            )
        ledger_tmp.replace(control_read_path)
        raise

    return control_out


def main() -> None:
    """CLI entrypoint for persistence control report."""
    parser = argparse.ArgumentParser(description="Descriptive persistence control reader.")
    parser.add_argument("--run-id", type=str, required=True, help="Persistence run ID (s1-persistence-<freeze_id>)")
    parser.add_argument("--out-run-id", type=str, required=True, help="Output run ID")
    parser.add_argument("--gap-run-id", type=str, required=True, help="Gap run ID containing gap.json (required)")
    parser.add_argument("--freeze", type=str, default=None, help="Optional FREEZE.yaml path override")
    parser.add_argument("--runs-dir", type=str, default=None, help="Optional runs/ directory override")

    args = parser.parse_args()

    run_persistence_control_report(
        run_id=args.run_id,
        out_run_id=args.out_run_id,
        gap_run_id=args.gap_run_id,
        freeze_path=args.freeze,
        runs_dir=args.runs_dir,
    )


if __name__ == "__main__":
    main()
