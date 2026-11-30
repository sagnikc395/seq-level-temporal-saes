"""Per-behavior probe runner taking activation arrays through RecordBatch, sweep, and score_test.

Ticket: Stage 1 runner (Part 2).
Loads frozen behavior dataset and extracted activation arrays into memory-mapped RecordBatches.
Performs strict count checks, field mappings, and manifest checksum verifications.
In dryrun mode: runs fit/select probe sweep with K=4, tau_max=3, no samedoc; prints label-free info only.
In final mode: enforces FREEZE.yaml validation, git clean check, runs full probe sweep with K=(2,4,6,8),
tau_max=7, include_samedoc=True, and executes probes.score_test() atomically in the same process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from stsae.measure import probes
from stsae.measure.features import RecordBatch
from stsae.positions import G_MIN_P


class LoaderResult(tuple):
    """8-tuple of RecordBatch arrays, carrying position-filter metadata."""

    def __new__(
        cls,
        t: np.ndarray,
        y: np.ndarray,
        split: np.ndarray,
        cluster: np.ndarray,
        pair: np.ndarray,
        record_key: np.ndarray,
        exclude: list[set[int]] | None,
        meta: list[dict[str, Any]] | None,
        *,
        kept_indices: np.ndarray | None = None,
        drop_stats: dict[str, Any] | None = None,
    ):
        instance = super().__new__(
            cls, (t, y, split, cluster, pair, record_key, exclude, meta)
        )
        instance.t = t
        instance.y = y
        instance.split = split
        instance.cluster = cluster
        instance.pair = pair
        instance.record_key = record_key
        instance.exclude = exclude
        instance.meta = meta
        instance.kept_indices = (
            kept_indices if kept_indices is not None else np.arange(len(t), dtype=np.int64)
        )
        instance.drop_stats = drop_stats or {}
        return instance

DOCUMENTED_SPLIT_COUNTS: dict[str, dict[str, dict[str, int]]] = {
    "entities": {
        "fit": {"records": 2194, "clusters": 870},
        "select": {"records": 882, "clusters": 372},
        "test": {"records": 898, "clusters": 405},
    },
    "structural": {
        "fit": {"records": 2000, "clusters": 1000},
        "select": {"records": 1000, "clusters": 500},
        "test": {"records": 1000, "clusters": 500},
    },
    "langswitch": {
        "fit": {"records": 2000, "clusters": 500},
        "select": {"records": 1000, "clusters": 250},
        "test": {"records": 1000, "clusters": 250},
    },
    "persistence": {
        "fit": {"records": 2000, "clusters": 2000},
        "select": {"records": 1000, "clusters": 1000},
        "test": {"records": 1000, "clusters": 1000},
    },
    # AxBench control, frozen v3 build (the builder's audit file; #10)
    "axbench": {
        "fit": {"records": 1506, "clusters": 749},
        "select": {"records": 742, "clusters": 360},
        "test": {"records": 722, "clusters": 361},
    },
}

ORIGINAL_SPLIT_COUNTS: dict[str, dict[str, dict[str, int]]] = {
    "entities": {
        "fit": {"records": 2206, "clusters": 875},
        "select": {"records": 888, "clusters": 373},
        "test": {"records": 906, "clusters": 409},
    },
    "structural": {
        "fit": {"records": 2000, "clusters": 1000},
        "select": {"records": 1000, "clusters": 500},
        "test": {"records": 1000, "clusters": 500},
    },
    "langswitch": {
        "fit": {"records": 2000, "clusters": 500},
        "select": {"records": 1000, "clusters": 250},
        "test": {"records": 1000, "clusters": 250},
    },
    "persistence": {
        "fit": {"records": 2000, "clusters": 2000},
        "select": {"records": 1000, "clusters": 1000},
        "test": {"records": 1000, "clusters": 1000},
    },
}

DEFAULT_BEHAVIOR_FILENAMES: dict[str, str] = {
    "entities": "multitoken_entity_v2.jsonl",
    "structural": "structural_v1.jsonl",
    "langswitch": "language_switch_v2.jsonl",
    "persistence": "persistence_v3.jsonl",
    "axbench": "axbench_concept_v3.jsonl",
}

REQUIRED_FREEZE_KEYS = (
    "freeze_id",
    "model_name",
    "model_revision",
    "model_commit_sha",
    "dtype",
    "hooks",
    "k_values",
    "tau_max",
    "verdict_rules_version",
    "behaviors",
    "run_id_prefix",
    "seed",
    "expected_dataset_sha256",
    "g_min_p",
    "primary_family",
    "bh_family",
    "dataset_provenance",
)


def compute_file_sha256(filepath: str | Path) -> str:
    """Compute SHA256 checksum of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def check_git_clean_src_configs(repo_root: Path | None = None) -> bool:
    """Check whether git status --porcelain is clean for src/ and configs/."""
    root = repo_root or Path(__file__).resolve().parents[3]
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "src", "configs"],
            cwd=root,
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
        return len(out) == 0
    except Exception:
        return False


def get_git_commit(repo_root: Path | None = None) -> str:
    """Return git rev-parse HEAD."""
    root = repo_root or Path(__file__).resolve().parents[3]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


def load_and_verify_freeze_file(freeze_path: Path) -> dict[str, Any]:
    """Load and validate FREEZE.yaml against the required template keys."""
    if not freeze_path.exists():
        raise FileNotFoundError(f"FREEZE file not found at {freeze_path}")

    with open(freeze_path, "r", encoding="utf-8") as f:
        freeze = yaml.safe_load(f)

    if not isinstance(freeze, dict):
        raise ValueError(f"FREEZE file at {freeze_path} must be a YAML mapping.")

    missing = [k for k in REQUIRED_FREEZE_KEYS if k not in freeze or freeze[k] is None]
    if missing:
        raise ValueError(f"FREEZE file missing required key(s): {missing}")

    if freeze.get("dtype") != "float32":
        raise ValueError(f"FREEZE dtype must be float32, got {freeze.get('dtype')}")

    if list(freeze.get("k_values", [])) != [2, 4, 6, 8]:
        raise ValueError(f"FREEZE k_values must be [2, 4, 6, 8], got {freeze.get('k_values')}")

    if int(freeze.get("tau_max", 0)) != 7:
        raise ValueError(f"FREEZE tau_max must be 7, got {freeze.get('tau_max')}")

    if int(freeze.get("g_min_p", 0)) != G_MIN_P:
        raise ValueError(f"FREEZE g_min_p must be 15, got {freeze.get('g_min_p')}")

    if list(freeze.get("hooks", [])) != [0, 4, 9, 11]:
        raise ValueError(f"FREEZE hooks must be exactly [0, 4, 9, 11], got {freeze.get('hooks')}")

    return freeze


def _get_unit_id(rec: dict[str, Any], behavior: str, idx: int) -> str:
    """Extract whole-unit grouping key (quad for langswitch, pair for others)."""
    if behavior == "langswitch":
        if "quad_id" in rec:
            return f"quad_{rec['quad_id']}"
        raise KeyError(f"Record {idx} missing 'quad_id' for langswitch")
    elif behavior in ("entities", "structural", "axbench"):
        if "pair_id" in rec:
            return f"pair_{rec['pair_id']}"
        raise KeyError(f"Record {idx} missing 'pair_id' for {behavior}")
    elif behavior == "persistence":
        if "doc_id" in rec:
            return f"doc_{rec['doc_id']}"
        elif "pair_id" in rec:
            return f"pair_{rec['pair_id']}"
        return f"rec_{idx}"
    else:
        if "pair_id" in rec:
            return f"pair_{rec['pair_id']}"
        return f"rec_{idx}"


def _get_t_val(rec: dict[str, Any], behavior: str, idx: int) -> int:
    """Extract evaluation position t."""
    if behavior == "langswitch":
        if "t" in rec:
            return int(rec["t"])
        elif "switch_index" in rec:
            return int(rec["switch_index"])
        else:
            raise KeyError(f"Record {idx} missing 't' or 'switch_index' for langswitch")
    else:
        if "t" not in rec:
            raise KeyError(f"Record {idx} missing 't' for behavior '{behavior}'")
        return int(rec["t"])


def _is_bad_record(rec: dict[str, Any], behavior: str, idx: int, g_min_p: int) -> bool:
    """Check if record has span[0] < g_min_p or t < g_min_p (label-blind).

    ``g_min_p`` is FREEZE.yaml's knob and is pinned to the contract's
    ``G_MIN_P``, so this rejects exactly the spans Stage 2's
    ``filter_spans_in_G`` rejects (#41).
    """
    t_val = _get_t_val(rec, behavior, idx)
    if t_val < g_min_p:
        return True
    span = rec.get("span")
    if isinstance(span, list) and len(span) > 0:
        span_start = int(span[0])
        if span_start < g_min_p:
            return True
    return False


def load_behavior_dataset(
    behavior: str,
    input_file: Path,
    check_documented_counts: bool = True,
    g_min_p: int = G_MIN_P,
) -> LoaderResult:
    """Parse frozen jsonl and construct RecordBatch field arrays per behavior rules."""
    records: list[dict[str, Any]] = []
    with open(input_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    N = len(records)
    if N == 0:
        raise ValueError(f"Dataset {input_file} contains 0 records.")

    # Step A: Label-blind unit drop (drop whole units where span[0] < g_min_p or t < g_min_p)
    bad_units: set[str] = set()
    for idx, rec in enumerate(records):
        unit_id = _get_unit_id(rec, behavior, idx)
        if _is_bad_record(rec, behavior, idx, g_min_p):
            bad_units.add(unit_id)

    kept_records: list[dict[str, Any]] = []
    kept_indices: list[int] = []
    dropped_records: list[dict[str, Any]] = []
    dropped_units: set[str] = set()

    for idx, rec in enumerate(records):
        unit_id = _get_unit_id(rec, behavior, idx)
        if unit_id in bad_units:
            dropped_records.append(rec)
            dropped_units.add(unit_id)
        else:
            kept_records.append(rec)
            kept_indices.append(idx)

    assert len(kept_records) + len(dropped_records) == N, (
        f"Kept ({len(kept_records)}) + dropped ({len(dropped_records)}) != original ({N})"
    )

    # Window reach counts for kept records
    k4_burn_in = 0
    k8_burn_in = 0
    for rec in kept_records:
        t_val = _get_t_val(rec, behavior, -1)
        if (t_val - 4 + 1) < g_min_p:
            k4_burn_in += 1
        if (t_val - 8 + 1) < g_min_p:
            k8_burn_in += 1

    drop_stats = {
        "behavior": behavior,
        "g_min_p": g_min_p,
        "original_records": N,
        "kept_records": len(kept_records),
        "dropped_records": len(dropped_records),
        "dropped_units": len(dropped_units),
        "k4_windows_reaching_burn_in": k4_burn_in,
        "k8_windows_reaching_burn_in": k8_burn_in,
    }

    if len(dropped_records) > 0:
        print(
            f"[{behavior}] Position filter (g_min_p={g_min_p}): dropped {len(dropped_records)} records "
            f"({len(dropped_units)} units). Kept {len(kept_records)}/{N} records.",
            flush=True,
        )
    print(
        f"[{behavior}] Windows reaching p < {g_min_p}: K=4: {k4_burn_in}, K=8: {k8_burn_in}.",
        flush=True,
    )

    # Step B: Build field arrays from kept_records
    t_list: list[int] = []
    y_list: list[int] = []
    split_list: list[str] = []
    cluster_list: list[str] = []
    pair_list: list[str] = []
    record_key_list: list[str] = []
    exclude_list: list[set[int]] | None = [] if behavior == "structural" else None
    meta_list: list[dict[str, Any]] | None = [] if behavior == "langswitch" else None

    # Track split counts
    counts_by_split: dict[str, dict[str, set[str] | int]] = {
        "fit": {"records": 0, "clusters": set()},
        "select": {"records": 0, "clusters": set()},
        "test": {"records": 0, "clusters": set()},
    }

    for idx, rec in enumerate(kept_records):
        t_val = _get_t_val(rec, behavior, idx)
        t_list.append(t_val)

        # Label y: boolean converted to 0 or 1
        if "label" not in rec:
            raise KeyError(f"Record {idx} missing 'label'")
        y_val = 1 if rec["label"] else 0
        y_list.append(y_val)

        # Split: fit, select, test
        if "split" not in rec:
            raise KeyError(f"Record {idx} missing 'split'")
        sp = str(rec["split"])
        if sp not in ("fit", "select", "test"):
            raise ValueError(f"Record {idx} has invalid split '{sp}'")
        split_list.append(sp)

        # Pair id
        if "pair_id" not in rec:
            raise KeyError(f"Record {idx} missing 'pair_id'")
        pair_val = f"pair_{rec['pair_id']}"
        pair_list.append(pair_val)

        # Cluster unit
        # structural = doc_id; entities = the record's own doc_id (pairs NOT merged); langswitch = quad_id
        if behavior == "structural":
            if "doc_id" not in rec:
                raise KeyError(f"Record {idx} missing 'doc_id' for structural")
            clust_val = str(rec["doc_id"])
        elif behavior == "entities":
            if "doc_id" not in rec:
                raise KeyError(f"Record {idx} missing 'doc_id' for entities")
            clust_val = str(rec["doc_id"])
        elif behavior == "langswitch":
            if "quad_id" not in rec:
                raise KeyError(f"Record {idx} missing 'quad_id' for langswitch")
            clust_val = f"quad_{rec['quad_id']}"
        elif behavior == "persistence":
            if "doc_id" not in rec:
                raise KeyError(f"Record {idx} missing 'doc_id' for persistence")
            clust_val = str(rec["doc_id"])
        elif behavior == "axbench":
            # the builder's cluster is the instruction hash (records sharing an instruction share a split)
            if "doc_id" not in rec:
                raise KeyError(f"Record {idx} missing 'doc_id' for axbench")
            clust_val = str(rec["doc_id"])
        else:
            raise ValueError(f"Unknown behavior '{behavior}'")
        cluster_list.append(clust_val)

        # Track counts for split validation
        counts_by_split[sp]["records"] += 1
        counts_by_split[sp]["clusters"].add(clust_val)

        # Record key: unique, stable identifier
        if "record_key" in rec:
            rkey = str(rec["record_key"])
        else:
            if behavior == "structural":
                rkey = f"struct_{rec['pair_id']}_{y_val}"
            elif behavior == "entities":
                rkey = f"entity_{rec['pair_id']}_{y_val}"
            elif behavior == "langswitch":
                if "doc_id" in rec and rec["doc_id"]:
                    rkey = str(rec["doc_id"])
                else:
                    cell = rec.get("cell", f"c{y_val}")
                    rkey = f"langswitch_{rec['quad_id']}_{cell}"
            elif behavior == "persistence":
                raise KeyError(f"Record {idx} missing required 'record_key' for persistence")
            else:
                rkey = f"rec_{idx}"
        record_key_list.append(rkey)

        # Exclude set: for structural only, positions o and c
        if behavior == "structural":
            if "o" not in rec or "c" not in rec:
                raise KeyError(f"Record {idx} missing 'o' or 'c' for structural exclude set")
            exclude_list.append({int(rec["o"]), int(rec["c"])})

        # Meta: for langswitch only, quad_id and source_article_id on every record
        if behavior == "langswitch":
            if "quad_id" not in rec:
                raise KeyError(f"Record {idx} missing 'quad_id' in langswitch record")
            quad_id_val = int(rec["quad_id"])

            # Map source_article_id from record fields
            if "source_article_id" in rec:
                src_art = str(rec["source_article_id"])
            elif "prefix_article_id" in rec:
                src_art = str(rec["prefix_article_id"])
            elif "suffix_article_id" in rec:
                src_art = str(rec["suffix_article_id"])
            else:
                raise KeyError(f"Record {idx} missing article identifier for source_article_id")

            meta_list.append({"quad_id": quad_id_val, "source_article_id": src_art})

    n_kept = len(kept_records)

    # Validate uniqueness of record keys
    if len(set(record_key_list)) != n_kept:
        raise ValueError(
            f"Duplicate record keys detected in behavior '{behavior}': "
            f"{n_kept} records but only {len(set(record_key_list))} unique keys."
        )

    # For persistence: two records sharing a doc_id must raise
    if behavior == "persistence":
        if len(set(cluster_list)) != n_kept:
            raise ValueError(
                f"Duplicate doc_id detected in persistence dataset: "
                f"{n_kept} records but only {len(set(cluster_list))} unique doc_ids."
            )

    # Validate documented counts if required
    if check_documented_counts and behavior in DOCUMENTED_SPLIT_COUNTS:
        doc_counts = DOCUMENTED_SPLIT_COUNTS[behavior]
        for sp in ("fit", "select", "test"):
            exp_recs = doc_counts[sp]["records"]
            exp_clusts = doc_counts[sp]["clusters"]
            got_recs = counts_by_split[sp]["records"]
            got_clusts = len(counts_by_split[sp]["clusters"])
            if got_recs != exp_recs or got_clusts != exp_clusts:
                raise ValueError(
                    f"Count mismatch for behavior '{behavior}' split '{sp}': "
                    f"expected {exp_recs} records across {exp_clusts} clusters, "
                    f"got {got_recs} records across {got_clusts} clusters."
                )

    return LoaderResult(
        np.asarray(t_list, dtype=np.int64),
        np.asarray(y_list, dtype=np.int64),
        np.asarray(split_list, dtype=object),
        np.asarray(cluster_list, dtype=object),
        np.asarray(pair_list, dtype=object),
        np.asarray(record_key_list, dtype=object),
        exclude_list,
        meta_list,
        kept_indices=np.asarray(kept_indices, dtype=np.int64),
        drop_stats=drop_stats,
    )


def run_behavior(
    behavior: str,
    acts_dir: str | Path,
    l8_hook: int = 9,
    l0_hook: int = 0,
    l4_hook: int = 4,
    l11_hook: int = 11,
    run_id: str | None = None,
    seed: int = 42,
    mode: str = "dryrun",
    input_file: str | Path | None = None,
    freeze_file: str | Path | None = None,
    runs_dir: str | Path | None = None,
    check_documented_counts: bool = True,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Execute per-behavior probe training and evaluation.

    Mode 'dryrun': runs probe sweep with K=4, tau_max=3, include_samedoc=False.
                   Fits L4 and L11 at K=4 only if available.
                   Prints label-free info only. Never calls score_test.
    Mode 'final': validates configs/stage1/FREEZE.yaml, enforces run_id convention,
                  verifies provenance and git clean status for src/ and configs/,
                  runs probe sweep for all 4 hooks (L8, L0, L4, L11) with K=(2,4,6,8),
                  tau_max=7, include_samedoc=True, and calls probes.score_test atomically
                  in the same process. Writes runs/<id>/metrics.json.
    """
    if mode not in ("dryrun", "final"):
        raise ValueError(f"Invalid mode '{mode}'. Must be 'dryrun' or 'final'.")

    root = repo_root or Path(__file__).resolve().parents[3]
    acts_path = Path(acts_dir)

    # Step 1: Manifest and array verification
    manifest_file = acts_path / "manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(f"manifest.json missing at {manifest_file}")

    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    if manifest.get("behavior") != behavior:
        raise ValueError(
            f"Manifest behavior '{manifest.get('behavior')}' does not match requested behavior '{behavior}'"
        )

    # Resolve input dataset file
    if input_file is not None:
        data_path = Path(input_file)
    else:
        fname = DEFAULT_BEHAVIOR_FILENAMES.get(behavior)
        if not fname:
            raise ValueError(f"No default dataset filename for behavior '{behavior}'")
        data_path = root / "data" / "behaviors" / fname

    if not data_path.exists():
        raise FileNotFoundError(f"Behavior dataset not found at {data_path}")

    # Re-verify input file sha256 against manifest
    data_sha = compute_file_sha256(data_path)
    if data_sha != manifest.get("input_sha256"):
        raise ValueError(
            f"Dataset sha256 mismatch against manifest: "
            f"file has {data_sha}, manifest has {manifest.get('input_sha256')}"
        )

    per_arr_sha = manifest.get("per_array_sha256", {})

    # Check activation array existence and sha256
    hooks_to_check = [("L8", l8_hook), ("L0", l0_hook)]
    if mode == "final":
        hooks_to_check.extend([("L4", l4_hook), ("L11", l11_hook)])
    else:
        # In dryrun, check L4 and L11 only if present
        for h_label, h_idx in [("L4", l4_hook), ("L11", l11_hook)]:
            if (acts_path / f"hs{h_idx}.npy").exists():
                hooks_to_check.append((h_label, h_idx))

    for h_label, h_idx in hooks_to_check:
        h_file = acts_path / f"hs{h_idx}.npy"
        if not h_file.exists():
            raise FileNotFoundError(f"{h_label} activation array not found at {h_file}")
        h_key = f"hs{h_idx}.npy"
        if h_key not in per_arr_sha:
            raise ValueError(f"Manifest missing sha256 entry for '{h_key}'")
        if compute_file_sha256(h_file) != per_arr_sha[h_key]:
            raise ValueError(f"Activation array {h_key} sha256 does not match manifest (tampered)")

    # Step 2: Load behavior dataset with position filter
    loader_res = load_behavior_dataset(
        behavior=behavior,
        input_file=data_path,
        check_documented_counts=check_documented_counts,
    )
    t_arr, y_arr, split_arr, cluster_arr, pair_arr, record_keys, exclude, meta = loader_res
    kept_indices = loader_res.kept_indices

    def _load_batch(h_idx: int) -> RecordBatch:
        arr_file = acts_path / f"hs{h_idx}.npy"
        H = np.load(arr_file, mmap_mode="r")
        if len(kept_indices) < H.shape[0]:
            H = H[kept_indices]
        return RecordBatch(
            H=H,
            t=t_arr,
            y=y_arr,
            split=split_arr,
            cluster=cluster_arr,
            pair=pair_arr,
            record_key=record_keys,
            exclude=exclude,
            meta=meta,
        )

    batch_l8 = _load_batch(l8_hook)
    batch_l0 = _load_batch(l0_hook)

    # Step 3: Execution based on mode
    if mode == "dryrun":
        eff_run_id = run_id or f"dryrun_{behavior}"
        print(f"=== DRYRUN MODE: {behavior} ===", flush=True)
        print(f"Records: {batch_l8.n_records}, Hidden dimension: {batch_l8.d}", flush=True)
        for sp in ("fit", "select", "test"):
            s_idx = batch_l8.get_split_indices(sp)
            pos_c = int(np.sum(batch_l8.y[s_idx] == 1))
            neg_c = int(np.sum(batch_l8.y[s_idx] == 0))
            print(f"  Split '{sp}': {len(s_idx)} records (pos={pos_c}, neg={neg_c})", flush=True)

        sw_l8 = probes.run_probe_sweep(
            batch=batch_l8,
            seed=seed,
            tau_max=3,
            k_values=(4,),
            include_samedoc=False,
        )
        sw_l0 = probes.run_probe_sweep(
            batch=batch_l0,
            seed=seed,
            tau_max=3,
            k_values=(4,),
            include_samedoc=False,
        )

        conv_l8 = {name: p.converged for name, p in sw_l8.probes.items()}
        edge_l8 = {name: p.c_at_edge for name, p in sw_l8.probes.items()}
        conv_l0 = {name: p.converged for name, p in sw_l0.probes.items()}
        edge_l0 = {name: p.c_at_edge for name, p in sw_l0.probes.items()}

        # Print ONLY label-free diagnostic information
        print(f"L8 fitted probes: {list(sw_l8.probes.keys())}", flush=True)
        print(f"L8 tau*: {sw_l8.tau_star}", flush=True)
        print(f"L8 converged flags: {conv_l8}", flush=True)
        print(f"L8 c_at_edge flags: {edge_l8}", flush=True)

        print(f"L0 fitted probes: {list(sw_l0.probes.keys())}", flush=True)
        print(f"L0 tau*: {sw_l0.tau_star}", flush=True)
        print(f"L0 converged flags: {conv_l0}", flush=True)
        print(f"L0 c_at_edge flags: {edge_l0}", flush=True)

        dryrun_res = {
            "mode": "dryrun",
            "behavior": behavior,
            "n_records": batch_l8.n_records,
            "l8_tau_star": sw_l8.tau_star,
            "l0_tau_star": sw_l0.tau_star,
            "l8_converged": conv_l8,
            "l0_converged": conv_l0,
            "drop_stats": loader_res.drop_stats,
        }

        # If L4 and L11 exist, fit them at K=4 only
        if (acts_path / f"hs{l4_hook}.npy").exists() and (acts_path / f"hs{l11_hook}.npy").exists():
            batch_l4 = _load_batch(l4_hook)
            batch_l11 = _load_batch(l11_hook)
            sw_l4 = probes.run_probe_sweep(
                batch=batch_l4,
                seed=seed,
                tau_max=3,
                k_values=(4,),
                include_samedoc=False,
            )
            sw_l11 = probes.run_probe_sweep(
                batch=batch_l11,
                seed=seed,
                tau_max=3,
                k_values=(4,),
                include_samedoc=False,
            )
            conv_l4 = {name: p.converged for name, p in sw_l4.probes.items()}
            conv_l11 = {name: p.converged for name, p in sw_l11.probes.items()}
            print(f"L4 fitted probes: {list(sw_l4.probes.keys())}", flush=True)
            print(f"L4 tau*: {sw_l4.tau_star}", flush=True)
            print(f"L4 converged flags: {conv_l4}", flush=True)
            print(f"L11 fitted probes: {list(sw_l11.probes.keys())}", flush=True)
            print(f"L11 tau*: {sw_l11.tau_star}", flush=True)
            print(f"L11 converged flags: {conv_l11}", flush=True)
            dryrun_res.update({
                "l4_tau_star": sw_l4.tau_star,
                "l11_tau_star": sw_l11.tau_star,
                "l4_converged": conv_l4,
                "l11_converged": conv_l11,
            })

        return dryrun_res

    # Final Mode
    if run_id is None:
        raise ValueError("--run-id is required for final mode")

    freeze_path = Path(freeze_file) if freeze_file else root / "configs" / "stage1" / "FREEZE.yaml"
    freeze = load_and_verify_freeze_file(freeze_path)

    # Validate run-id convention: s1-<behavior>-<freeze_id>
    expected_run_id = f"s1-{behavior}-{freeze['freeze_id']}"
    if run_id != expected_run_id:
        raise ValueError(
            f"run_id '{run_id}' does not match enforced convention '{expected_run_id}'"
        )

    # Manifest matches freeze file
    if manifest.get("model_name") != freeze.get("model_name"):
        raise ValueError(
            f"Manifest model_name '{manifest.get('model_name')}' != FREEZE '{freeze.get('model_name')}'"
        )
    if manifest.get("model_revision") != freeze.get("model_revision"):
        raise ValueError(
            f"Manifest model_revision '{manifest.get('model_revision')}' != FREEZE '{freeze.get('model_revision')}'"
        )

    # Verify model commit sha
    manifest_commit = manifest.get("model_commit_sha")
    freeze_commit = freeze.get("model_commit_sha")
    if not manifest_commit or manifest_commit != freeze_commit:
        raise ValueError(
            f"Manifest model_commit_sha '{manifest_commit}' != FREEZE '{freeze_commit}'"
        )
    if manifest_commit == "UNKNOWN":
        raise ValueError("model_commit_sha is UNKNOWN; final mode requires resolved commit sha")

    # Verify hooks
    freeze_hooks = freeze.get("hooks", [])
    for h_label, h_idx in [("L8", l8_hook), ("L0", l0_hook), ("L4", l4_hook), ("L11", l11_hook)]:
        if h_idx not in freeze_hooks:
            raise ValueError(f"{h_label} hook {h_idx} not in FREEZE hooks {freeze_hooks}")

    # Verify dataset sha
    exp_data_shas = freeze.get("expected_dataset_sha256", {})
    if behavior not in exp_data_shas or manifest.get("input_sha256") != exp_data_shas[behavior]:
        raise ValueError(
            f"Manifest input_sha256 does not match FREEZE expected sha256 for behavior '{behavior}'"
        )

    # Verify dataset provenance block
    manifest_prov = manifest.get("dataset_provenance")
    freeze_prov = freeze.get("dataset_provenance", {}).get(behavior)
    if manifest_prov is None:
        raise ValueError(f"Manifest missing dataset_provenance for '{behavior}'")
    if freeze_prov is None:
        raise ValueError(f"FREEZE missing dataset_provenance for '{behavior}'")
    if manifest_prov != freeze_prov:
        raise ValueError(
            f"Manifest dataset_provenance does not match FREEZE for behavior '{behavior}': "
            f"manifest={manifest_prov}, freeze={freeze_prov}"
        )

    # Refuse any UNKNOWN in manifest dataset_provenance in final mode
    unknown_prov_fields = [k for k, v in manifest_prov.items() if v == "UNKNOWN"]
    if unknown_prov_fields:
        raise ValueError(
            f"Dataset provenance for behavior '{behavior}' contains UNKNOWN field(s): {unknown_prov_fields}. "
            f"Final mode refuses unpinned/unknown provenance."
        )

    # Git working tree clean check
    if not check_git_clean_src_configs(repo_root=root):
        raise RuntimeError(
            "Git working tree for src/ and configs/ is dirty. Final run refuses to execute on uncommitted code."
        )

    # Check that runs/<run_id>/TEST_READ does not exist
    runs_root = Path(runs_dir) if runs_dir else root / "runs"
    test_read_path = runs_root / run_id / "TEST_READ"
    if test_read_path.exists():
        raise FileExistsError(
            f"Ledger file TEST_READ already exists at {test_read_path}; refusing final run."
        )

    freeze_seed = int(freeze.get("seed", 42))

    print(f"=== FINAL MODE: {behavior} (run_id={run_id}) ===", flush=True)
    print(f"Records: {batch_l8.n_records}, seed: {freeze_seed}", flush=True)

    # Load batches for all 4 hooks
    batch_l4 = _load_batch(l4_hook)
    batch_l11 = _load_batch(l11_hook)

    # Run full sweeps with K=(2,4,6,8), tau_max=7, include_samedoc=True for all 4 hooks
    sw_l8 = probes.run_probe_sweep(
        batch=batch_l8,
        seed=freeze_seed,
        tau_max=7,
        k_values=(2, 4, 6, 8),
        include_samedoc=True,
    )
    sw_l0 = probes.run_probe_sweep(
        batch=batch_l0,
        seed=freeze_seed,
        tau_max=7,
        k_values=(2, 4, 6, 8),
        include_samedoc=True,
    )
    sw_l4 = probes.run_probe_sweep(
        batch=batch_l4,
        seed=freeze_seed,
        tau_max=7,
        k_values=(2, 4, 6, 8),
        include_samedoc=True,
    )
    sw_l11 = probes.run_probe_sweep(
        batch=batch_l11,
        seed=freeze_seed,
        tau_max=7,
        k_values=(2, 4, 6, 8),
        include_samedoc=True,
    )

    # Execute atomic score_test in the same process with ALL 4 sweeps
    score_res = probes.score_test(
        run_id=run_id,
        sweeps={"L8": sw_l8, "L0": sw_l0, "L4": sw_l4, "L11": sw_l11},
        _test_only_runs_dir_override=runs_dir,
    )

    target_run_dir = runs_root / run_id
    meta_path = target_run_dir / "test_metadata.json"
    print(f"Final run completed successfully.", flush=True)
    print(f"test_metadata.json written to: {meta_path}", flush=True)
    conv_l8 = {name: p.converged for name, p in sw_l8.probes.items()}
    edge_l8 = {name: p.c_at_edge for name, p in sw_l8.probes.items()}
    conv_l0 = {name: p.converged for name, p in sw_l0.probes.items()}
    edge_l0 = {name: p.c_at_edge for name, p in sw_l0.probes.items()}
    print(f"L8 converged flags: {conv_l8}", flush=True)
    print(f"L8 c_at_edge flags: {edge_l8}", flush=True)
    print(f"L0 converged flags: {conv_l0}", flush=True)
    print(f"L0 c_at_edge flags: {edge_l0}", flush=True)

    # Write runs/<run_id>/metrics.json atomically
    metrics_path = target_run_dir / "metrics.json"
    metrics_data = {
        "run_id": run_id,
        "behavior": behavior,
        "mode": "final",
        "model_repo": manifest.get("model_repo"),
        "model_commit_sha": manifest_commit,
        "tokenizer": manifest.get("tokenizer"),
        "dataset_provenance": manifest_prov,
        "freeze_provenance": freeze_prov,
        "git_commit": manifest.get("git_commit", get_git_commit(repo_root=root)),
        "position_filter_stats": loader_res.drop_stats,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp_metrics = target_run_dir / f"metrics.json.tmp.{os.getpid()}"
    with open(tmp_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)
    tmp_metrics.replace(metrics_path)
    print(f"metrics.json written to: {metrics_path}", flush=True)

    # Print proposed one-line docs/experiment_log.md entry
    commit_rev = get_git_commit(repo_root=root)
    device_str = manifest.get("device", "cpu")
    gpu_str = manifest.get("gpu_name")
    hw_str = f"{device_str}:{gpu_str}" if gpu_str else device_str
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    l8_key = f"hs{l8_hook}.npy"

    proposed_log_line = (
        f"| {today_str} | {run_id} | {behavior} | dataset_sha={data_sha[:10]}... | "
        f"acts_sha={per_arr_sha[l8_key][:10]}... | commit={commit_rev[:8]} | "
        f"hooks=0,4,9,11 | dtype=fp32 | seed={freeze_seed} | {hw_str} |"
    )
    print(f"\nProposed docs/experiment_log.md entry (NOT written):\n{proposed_log_line}\n", flush=True)

    return {
        "mode": "final",
        "run_id": run_id,
        "behavior": behavior,
        "test_metadata_path": str(meta_path),
        "metrics_path": str(metrics_path),
        "proposed_log_line": proposed_log_line,
        "score_test_result": score_res,
        "drop_stats": loader_res.drop_stats,
    }


def main() -> None:
    """CLI entrypoint for run_behavior.py."""
    parser = argparse.ArgumentParser(description="Run probe sweeps and evaluation for a Stage 1 behavior.")
    parser.add_argument("--behavior", type=str, required=True, choices=("entities", "structural", "langswitch", "persistence", "axbench"), help="Behavior name")
    parser.add_argument("--acts-dir", type=str, required=True, help="Directory containing extractor outputs (manifest.json and hs*.npy)")
    parser.add_argument("--l8-hook", type=int, default=9, help="Layer 8 hidden_states hook index (default: 9)")
    parser.add_argument("--l0-hook", type=int, default=0, help="Layer 0 hidden_states hook index (default: 0)")
    parser.add_argument("--l4-hook", type=int, default=4, help="Layer 4 hidden_states hook index (default: 4)")
    parser.add_argument("--l11-hook", type=int, default=11, help="Layer 11 hidden_states hook index (default: 11)")
    parser.add_argument("--run-id", type=str, default=None, help="Run ID (required for final mode)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for probes (default: 42)")
    parser.add_argument("--mode", type=str, required=True, choices=("dryrun", "final"), help="Execution mode")
    parser.add_argument("--input-file", type=str, default=None, help="Optional dataset jsonl override")
    parser.add_argument("--freeze-file", type=str, default=None, help="Optional FREEZE.yaml path override")
    parser.add_argument("--runs-dir", type=str, default=None, help="Optional runs/ directory override")

    args = parser.parse_args()

    run_behavior(
        behavior=args.behavior,
        acts_dir=args.acts_dir,
        l8_hook=args.l8_hook,
        l0_hook=args.l0_hook,
        l4_hook=args.l4_hook,
        l11_hook=args.l11_hook,
        run_id=args.run_id,
        seed=args.seed,
        mode=args.mode,
        input_file=args.input_file,
        freeze_file=args.freeze_file,
        runs_dir=args.runs_dir,
    )


if __name__ == "__main__":
    main()
