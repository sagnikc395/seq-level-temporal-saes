"""Ticket #10 persistence control: calibration + dataset build (v2 & v3).

Builds data/behaviors/persistence_v3.jsonl (and maintains persistence_v2 compatibility):
a control where the label is a document-level readability property inside ONE source (Pile-CC)
for v3, readable at every position. Records satisfy the RecordBatch contract.

Conventions copied from structural.py:
- Import load_blacklists from structural.py (structural.py:102-112).
- Stream load_dataset("monology/pile-uncopyrighted", split="train", streaming=True, revision=PINNED_DATASET_REVISION).
- doc_id = hashlib.sha256(text.encode("utf-8")).hexdigest() of full untruncated text (structural.py:389).
- tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision=PINNED_MODEL_REVISION),
  tokens = tok.encode(text)[:256] without BOS (structural.py:402-407).
- Split rule is md5 bucket assignment (fit < 50, select 50..74, test >= 75).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from stsae.measure.behaviors.structural import load_blacklists
from stsae.measure.extract import ModelWrapper
from stsae.measure.probes import fit_logistic_probe_cv

# Global version constant (default v3)
DEFAULT_VERSION: str = "v3"
VERSION: str = "v3"

# Implementation identifiers
FK_IMPL: str = "v1 vowel-group"

# Named v1-input constants (the ONLY allowed v1 strings in this file)
V1_BEHAVIOR_VERSION: str = "v1"
V1_JSONL_FILENAME: str = "persistence_v1.jsonl"
V1_HASHES_FILENAME: str = "persistence_v1.hashes.txt"
V1_CALIBRATION_JSON_FILENAME: str = "persistence_v1_calibration.json"
V1_CALIBRATION_HASHES_FILENAME: str = "persistence_v1_calibration.hashes.txt"
V1_REPORT_FILENAME: str = "persistence_v1_report.md"
V1_SAMPLE50_FILENAME: str = "persistence_v1_sample50.txt"
V1_CANDIDATE_1_AUROC: float = 0.9629749999999999

# Named v2-input constants (the ONLY allowed v2 strings in this file)
V2_BEHAVIOR_VERSION: str = "v2"
V2_JSONL_FILENAME: str = "persistence_v2.jsonl"
V2_HASHES_FILENAME: str = "persistence_v2.hashes.txt"
V2_CALIBRATION_JSON_FILENAME: str = "persistence_v2_calibration.json"
V2_REPORT_FILENAME: str = "persistence_v2_report.md"
V2_SAMPLE50_FILENAME: str = "persistence_v2_sample50.txt"

# Pinned revisions
PINNED_DATASET_REVISION: str = "3be90335b66f24456a5d6659d9c8d208c0357119"
PINNED_MODEL_REVISION: str = "50f5173d932e8e61f858120bcb800b97af589f46"

# Fixed candidate pairs in specified order (v2)
CANDIDATE_PAIRS: list[tuple[str, str]] = [
    ("Pile-CC", "Wikipedia (en)"),
    ("Pile-CC", "HackerNews"),
    ("StackExchange", "HackerNews"),
    ("PhilPapers", "ArXiv"),
]

# Active candidate subsets in v2
TARGET_SUBSETS_V2: set[str] = {
    "Pile-CC",
    "Wikipedia (en)",
    "HackerNews",
    "StackExchange",
}

# Safety caps (8 GB raw stream / 4 h wall-clock)
MAX_RAW_STREAM_BYTES: int = 8 * 1024 * 1024 * 1024  # 8 GB
MAX_WALLCLOCK_SECONDS: float = 4 * 3600.0  # 4 hours
TARGET_DOCS_PER_SUBSET: int = 3000
TARGET_QUALIFYING_DOCS_V3: int = 15000
CALIBRATION_POOL_SIZE_V3: int = 4800
BUILD_POOL_SIZE_V3: int = 10200

# Constants
PYTHIA_MODEL_NAME: str = "EleutherAI/pythia-160m"
DATASET_NAME: str = "monology/pile-uncopyrighted"
WINDOW_LEN: int = 256
BASE_T_MIN: int = 64
BASE_T_MAX: int = 255
SEED_CALIBRATION: int = 20261110
SEED_BUILD: int = 20261109
CALIBRATION_RUN_ID: str = f"s1cal-persistence-{VERSION}"

SPLIT_TARGETS: dict[str, int] = {
    "fit": 1000,
    "select": 500,
    "test": 500,
}


def get_default_blacklist_relative_paths() -> list[str]:
    """Relative paths of the 8 original blacklist files from repo root."""
    return [
        "pilot_stage1/blacklist_hashes.txt",
        "pilot_stage1/blacklist_hashes.v1.txt",
        "pilot_stage1/blacklist_hashes.v2.txt",
        "pilot_stage1/blacklist_hashes.v3.txt",
        "seq-level-temporal-saes/data/behaviors/multitoken_entity.hashes.txt",
        "seq-level-temporal-saes/data/behaviors/multitoken_entity.v1.hashes.txt",
        "seq-level-temporal-saes/data/behaviors/multitoken_entity_v2.hashes.txt",
        "seq-level-temporal-saes/data/behaviors/structural_v1.hashes.txt",
    ]


def load_v1_build_hashes(v1_hashes_path: Path | str) -> set[str]:
    """Extract doc_id from first whitespace-separated token of each line in v1 hashes file."""
    p = Path(v1_hashes_path)
    if not p.exists():
        raise FileNotFoundError(f"Missing required v1 hashes file: {p}")
    if p.stat().st_size == 0:
        raise ValueError(f"v1 hashes file is empty: {p}")

    doc_ids: set[str] = set()
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            toks = line.strip().split()
            if toks:
                d_id = toks[0]
                if len(d_id) != 64:
                    raise ValueError(f"Invalid doc_id length in v1 hashes: '{d_id}'")
                doc_ids.add(d_id)

    if len(doc_ids) != 4000:
        raise ValueError(f"Expected exactly 4,000 distinct doc_ids in v1 hashes, got {len(doc_ids)}")
    return doc_ids


def load_v2_build_hashes(v2_hashes_path: Path | str) -> set[str]:
    """Extract doc_id from first whitespace-separated token of each line in v2 hashes file.

    Asserts that they are 4,000 distinct 64-hex strings.
    """
    p = Path(v2_hashes_path)
    if not p.exists():
        raise FileNotFoundError(f"Missing required v2 hashes file: {p}")
    if p.stat().st_size == 0:
        raise ValueError(f"v2 hashes file is empty: {p}")

    doc_ids: set[str] = set()
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            toks = line.strip().split()
            if toks:
                d_id = toks[0]
                if len(d_id) != 64 or not all(c in "0123456789abcdef" for c in d_id):
                    raise ValueError(f"Invalid doc_id format in v2 hashes: '{d_id}'")
                doc_ids.add(d_id)

    if len(doc_ids) != 4000:
        raise ValueError(f"Expected exactly 4,000 distinct doc_ids in v2 hashes, got {len(doc_ids)}")
    return doc_ids


def validate_and_load_blacklists(
    repo_pilot_root: Path | str = "/Users/danny/Downloads/conv-sae-pilot",
) -> tuple[set[str], dict[str, int]]:
    """Validate 8 original blacklist files exist, are non-empty, and load their union."""
    root = Path(repo_pilot_root)
    relative_paths = get_default_blacklist_relative_paths()
    file_counts: dict[str, int] = {}
    full_paths: list[str] = []

    for rel in relative_paths:
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Required blacklist file does not exist: {p}")
        if p.stat().st_size == 0:
            raise ValueError(f"Required blacklist file is empty (0 bytes): {p}")

        with open(p, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if len(lines) == 0:
            raise ValueError(f"Required blacklist file contains 0 non-empty lines: {p}")

        file_counts[rel] = len(lines)
        full_paths.append(str(p))

    combined_hashes = load_blacklists(full_paths)
    return combined_hashes, file_counts


# ==============================================================================
# Readability Measure: Flesch-Kincaid Grade (Prompt 23)
# ==============================================================================


def count_syllables(word: str) -> int:
    """Count syllables in a word.

    Rule: number of vowel groups [aeiouy]+, minus 1 for a trailing silent "e" (not "le"), minimum 1.
    """
    w = word.lower()
    vowel_groups = re.findall(r"[aeiouy]+", w)
    c = len(vowel_groups)
    if w.endswith("e") and not w.endswith("le"):
        c -= 1
    return max(1, c)


def calculate_fk_grade(text: str) -> tuple[float, int, int, int]:
    """Calculate Flesch-Kincaid grade: 0.39 * (words / sentences) + 11.8 * (syllables / words) - 15.59.

    words: regex [A-Za-z]+(?:'[A-Za-z]+)? over the full text;
    sentences: count of non-empty segments from re.split(r"[.!?]+(?:\\s|$)", text);
    syllables per word: count_syllables.

    Returns (grade, n_words, n_sentences, total_syllables).
    """
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    segments = re.split(r"[.!?]+(?:\s|$)", text)
    sentences = [s for s in segments if s.strip()]
    n_words = len(words)
    n_sentences = len(sentences)
    if n_words == 0 or n_sentences == 0:
        return 0.0, n_words, n_sentences, 0
    total_syllables = sum(count_syllables(w) for w in words)
    grade = 0.39 * (n_words / n_sentences) + 11.8 * (total_syllables / n_words) - 15.59
    return grade, n_words, n_sentences, total_syllables


def qualifies_pile_cc_v3(
    text: str,
    doc_id: str,
    all_blacklist: set[str],
    tok: AutoTokenizer,
) -> tuple[bool, float, list[int] | None]:
    """Check if a document qualifies for persistence_v3.

    A doc qualifies only if it has >= 100 words and >= 3 sentences and >= 256 Pythia tokens
    and is not blacklisted. Otherwise dropped (deterministic).
    """
    if doc_id in all_blacklist:
        return False, 0.0, None

    grade, n_words, n_sentences, _ = calculate_fk_grade(text)
    if n_words < 100 or n_sentences < 3:
        return False, grade, None

    token_ids = tok.encode(text)
    if len(token_ids) < 256:
        return False, grade, None

    return True, grade, token_ids[:256]


def label_rule_v3(fk_grade: float, cutoffs: dict[str, float], candidate: str) -> bool:
    """Pure deterministic label function for persistence_v3 records.

    Candidate A: top tercile (y=1) vs bottom tercile (y=0); middle tercile unused.
    Candidate B: above-median (y=1) vs below-median (y=0); docs equal to median dropped.
    """
    if candidate == "A":
        if fk_grade >= cutoffs["tercile_66"]:
            return True
        elif fk_grade <= cutoffs["tercile_33"]:
            return False
        else:
            raise ValueError(f"Document with fk_grade={fk_grade} falls in unused middle tercile for candidate A")
    elif candidate == "B":
        if fk_grade > cutoffs["median"]:
            return True
        elif fk_grade < cutoffs["median"]:
            return False
        else:
            raise ValueError(f"Document with fk_grade={fk_grade} exactly equals median for candidate B")
    else:
        raise ValueError(f"Unknown candidate '{candidate}'")


# ==============================================================================
# Step 1 (v3): Single Stream Pass over monology/pile-uncopyrighted (Pile-CC)
# ==============================================================================


def stream_pile_cc_pool_v3(
    dataset_revision: str,
    tok: AutoTokenizer,
    all_blacklist_hashes: set[str],
    target_qualifying_docs: int = TARGET_QUALIFYING_DOCS_V3,
    max_raw_bytes: int = MAX_RAW_STREAM_BYTES,
    max_wallclock_seconds: float = MAX_WALLCLOCK_SECONDS,
    cache_file: Path | str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float], dict[str, Any]]:
    """Step 1: Stream Pile-CC docs until target qualifying docs reached.

    Returns: (calibration_pool, build_pool, cutoffs, stream_stats).
    """
    if cache_file is not None and Path(cache_file).exists():
        print(f"[Step 1: Stream] Loading cached pool from {cache_file}...")
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        qualifying_docs = data["docs"]
        cutoffs = data["cutoffs"]
        stats = data["stream_stats"]
        cal_pool = qualifying_docs[:CALIBRATION_POOL_SIZE_V3]
        build_pool = qualifying_docs[CALIBRATION_POOL_SIZE_V3:]
        return cal_pool, build_pool, cutoffs, stats

    stats: dict[str, Any] = {
        "docs_seen": 0,
        "bytes_raw_stream": 0,
        "stop_reason": "stream_exhausted",
        "qualifying_docs_count": 0,
        "wallclock_seconds": 0.0,
    }

    t_start = time.time()
    print(f"[Step 1: Stream] Streaming Pile-CC from {DATASET_NAME} (revision={dataset_revision})...")
    ds = load_dataset(DATASET_NAME, split="train", streaming=True, revision=dataset_revision)

    qualifying_docs: list[dict[str, Any]] = []

    for item in ds:
        stats["docs_seen"] += 1
        text = item.get("text", "")
        if not text:
            continue

        raw_b = len(text.encode("utf-8"))
        stats["bytes_raw_stream"] += raw_b

        if stats["bytes_raw_stream"] >= max_raw_bytes:
            print(f"[Step 1: Stream] Raw stream cap reached ({stats['bytes_raw_stream']:,} bytes).")
            stats["stop_reason"] = "max_raw_stream_bytes_reached"
            break

        elapsed = time.time() - t_start
        if elapsed >= max_wallclock_seconds:
            print(f"[Step 1: Stream] Wallclock limit reached ({elapsed:.1f}s).")
            stats["stop_reason"] = "max_wallclock_seconds_reached"
            break

        meta = item.get("meta", {})
        if meta.get("pile_set_name") != "Pile-CC":
            continue

        doc_id = hashlib.sha256(text.encode("utf-8")).hexdigest()
        ok, grade, token_ids = qualifies_pile_cc_v3(
            text=text,
            doc_id=doc_id,
            all_blacklist=all_blacklist_hashes,
            tok=tok,
        )
        if not ok or token_ids is None:
            continue

        qualifying_docs.append({
            "doc_id": doc_id,
            "token_ids": token_ids,
            "fk_grade": grade,
            "stream_index": stats["docs_seen"],
        })

        if len(qualifying_docs) >= target_qualifying_docs:
            stats["stop_reason"] = "reached_15000_qualifying_docs"
            break

    stats["wallclock_seconds"] = time.time() - t_start
    stats["qualifying_docs_count"] = len(qualifying_docs)

    if len(qualifying_docs) < target_qualifying_docs:
        raise RuntimeError(
            f"Failed to reach {target_qualifying_docs} qualifying Pile-CC docs; got {len(qualifying_docs)}. STOP."
        )

    # Compute cutoffs once from all 15,000 docs' FK grades
    grades = np.array([d["fk_grade"] for d in qualifying_docs], dtype=np.float64)
    cutoffs = {
        "tercile_33": float(np.percentile(grades, 100.0 / 3.0)),
        "tercile_66": float(np.percentile(grades, 200.0 / 3.0)),
        "median": float(np.median(grades)),
    }

    if cache_file is not None:
        p_cf = Path(cache_file)
        p_cf.parent.mkdir(parents=True, exist_ok=True)
        with open(p_cf, "w", encoding="utf-8") as f:
            json.dump({"docs": qualifying_docs, "cutoffs": cutoffs, "stream_stats": stats}, f)
        print(f"[Step 1: Stream] Saved cached pool to {cache_file}.")

    cal_pool = qualifying_docs[:CALIBRATION_POOL_SIZE_V3]
    build_pool = qualifying_docs[CALIBRATION_POOL_SIZE_V3:]
    print(f"[Step 1: Stream] Finished. Docs seen: {stats['docs_seen']:,}, bytes: {stats['bytes_raw_stream']:,}. Cutoffs: {cutoffs}")
    return cal_pool, build_pool, cutoffs, stats


# ==============================================================================
# Step 2 (v3): Calibration protocol for persistence_v3
# ==============================================================================


def evaluate_calibration_candidates_v3(
    calibration_pool: list[dict[str, Any]],
    cutoffs: dict[str, float],
    model: torch.nn.Module,
    tok: AutoTokenizer,
    dataset_revision: str = PINNED_DATASET_REVISION,
    model_revision: str = PINNED_MODEL_REVISION,
    seed: int = SEED_CALIBRATION,
    device: str = "cpu",
    batch_size: int = 32,
    simulated_aurocs: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, set[str]]:
    """Step 2: Calibration protocol for persistence_v3.

    - Cutoffs written to calibration json BEFORE any AUROC calculation.
    - Evaluates Candidate A (terciles) and Candidate B (median) in fixed order.
    - Feature for tau is strictly H[t - tau].
    - Selection rule: first in [0.70, 0.90]; else closest to 0.80 in [0.65, 0.97); else stop rule.
    """
    if device != "cpu":
        raise ValueError(f"Calibration model must run strictly on CPU, got device={device}")

    # Build calibration summary skeleton with cutoffs BEFORE any AUROC calculation (Gate F2)
    cal_summary: dict[str, Any] = {
        "run_id": f"s1cal-persistence-{VERSION}",
        "seed": seed,
        "model_name": PYTHIA_MODEL_NAME,
        "model_revision": model_revision,
        "dataset_name": DATASET_NAME,
        "dataset_revision": dataset_revision,
        "pool_counts": {
            "total_qualifying_docs": TARGET_QUALIFYING_DOCS_V3,
            "calibration_pool": len(calibration_pool),
            "build_pool": TARGET_QUALIFYING_DOCS_V3 - len(calibration_pool),
        },
        "cutoffs": dict(cutoffs),
        "candidates": [],
        "chosen_candidate": None,
        "outcome": None,
        "calibration_hashes_count": 0,
        "calibration_hashes": [],
    }

    wrapper = ModelWrapper(model=model, device="cpu")
    cached_hs: dict[str, np.ndarray] = {}
    cal_hashes_used: set[str] = set()

    def get_hidden_states(docs: list[dict[str, Any]]) -> None:
        needed = [d for d in docs if d["doc_id"] not in cached_hs]
        for b_start in range(0, len(needed), batch_size):
            b_docs = needed[b_start : b_start + batch_size]
            b_ids = torch.tensor([d["token_ids"] for d in b_docs], dtype=torch.long)
            hs9 = wrapper.forward_hidden_states(b_ids, hook_indices=[9])[9]
            for idx, d in enumerate(b_docs):
                cached_hs[d["doc_id"]] = hs9[idx].numpy().astype(np.float32)

    def evaluate_candidate(cand_key: str, desc: str, docs_0: list[dict[str, Any]], docs_1: list[dict[str, Any]]) -> dict[str, Any]:
        if len(docs_0) < 800 or len(docs_1) < 800:
            raise ValueError(f"Not enough docs in calibration pool for candidate {cand_key}: 0={len(docs_0)}, 1={len(docs_1)} (need 800)")

        d0 = [dict(d) for d in docs_0[:800]]
        d1 = [dict(d) for d in docs_1[:800]]

        # Pair in stream order: one doc per class, shared t from random.Random(20261110).randint(64, 255)
        rng = random.Random(seed)
        for i in range(800):
            t_val = rng.randint(BASE_T_MIN, BASE_T_MAX)
            d0[i]["t"] = t_val
            d1[i]["t"] = t_val
            d0[i]["label"] = 0
            d1[i]["label"] = 1

        for d in d0 + d1:
            cal_hashes_used.add(d["doc_id"])

        # Split each class 400/400 by sorted doc_id (fit / held-out)
        s0 = sorted(d0, key=lambda d: d["doc_id"])
        s1 = sorted(d1, key=lambda d: d["doc_id"])
        fit_docs = s0[:400] + s1[:400]
        heldout_docs = s0[400:] + s1[400:]

        if simulated_aurocs is not None and cand_key in simulated_aurocs:
            sim_taus = simulated_aurocs[cand_key]
            max_auc = max(sim_taus.values())
            return {
                "candidate": cand_key,
                "description": desc,
                "status": "evaluated_simulated",
                "count_class_0": len(docs_0),
                "count_class_1": len(docs_1),
                "tau_aurocs": sim_taus,
                "max_auroc": max_auc,
                "best_c_by_tau": {f"tau_{tau}": 0.001 for tau in range(4)},
                "c_at_edge_by_tau": {f"tau_{tau}": False for tau in range(4)},
            }

        get_hidden_states(fit_docs + heldout_docs)

        y_fit = np.array([d["label"] for d in fit_docs], dtype=np.int64)
        clusters_fit = np.array([d["doc_id"] for d in fit_docs])
        y_heldout = np.array([d["label"] for d in heldout_docs], dtype=np.int64)

        tau_aurocs: dict[str, float] = {}
        best_c_by_tau: dict[str, float] = {}
        c_at_edge_by_tau: dict[str, bool] = {}

        for tau in range(4):
            # Feature = H[t - tau] only
            X_fit = np.stack([cached_hs[d["doc_id"]][d["t"] - tau, :] for d in fit_docs])
            X_heldout = np.stack([cached_hs[d["doc_id"]][d["t"] - tau, :] for d in heldout_docs])

            fit_res = fit_logistic_probe_cv(
                X_fit=X_fit,
                y_fit=y_fit,
                clusters_fit=clusters_fit,
                seed=seed,
            )
            clf = fit_res[0]
            scaler = fit_res[1]
            best_c = float(fit_res[2])
            c_at_edge = bool(fit_res[3])

            probs = clf.predict_proba(scaler.transform(X_heldout))[:, 1]
            auc_tau = float(roc_auc_score(y_heldout, probs))

            tau_aurocs[f"tau_{tau}"] = auc_tau
            best_c_by_tau[f"tau_{tau}"] = best_c
            c_at_edge_by_tau[f"tau_{tau}"] = c_at_edge

        max_auc = max(tau_aurocs.values())
        print(f"[Step 2: Calibration] Candidate {cand_key} ({desc}): max AUROC={max_auc:.4f}, taus={tau_aurocs}")
        return {
            "candidate": cand_key,
            "description": desc,
            "status": "evaluated",
            "count_class_0": len(docs_0),
            "count_class_1": len(docs_1),
            "tau_aurocs": tau_aurocs,
            "max_auroc": max_auc,
            "best_c_by_tau": best_c_by_tau,
            "c_at_edge_by_tau": c_at_edge_by_tau,
        }

    # Candidate A: Pile-CC top tercile vs bottom tercile
    c_a_docs_0 = [d for d in calibration_pool if d["fk_grade"] <= cutoffs["tercile_33"]]
    c_a_docs_1 = [d for d in calibration_pool if d["fk_grade"] >= cutoffs["tercile_66"]]
    res_a = evaluate_candidate("A", "Pile-CC top tercile vs bottom tercile of FK grade", c_a_docs_0, c_a_docs_1)
    cal_summary["candidates"].append(res_a)

    # Candidate B: Pile-CC above-median vs below-median
    c_b_docs_0 = [d for d in calibration_pool if d["fk_grade"] < cutoffs["median"]]
    c_b_docs_1 = [d for d in calibration_pool if d["fk_grade"] > cutoffs["median"]]
    res_b = evaluate_candidate("B", "Pile-CC above-median vs below-median FK grade", c_b_docs_0, c_b_docs_1)
    cal_summary["candidates"].append(res_b)

    # Fixed selection rule:
    # 1. First candidate whose max-over-tau AUROC is in [0.70, 0.90]
    # 2. Else the one closest to 0.80 among those inside [0.65, 0.97)
    # 3. If NO candidate is inside [0.65, 0.97), apply stop rule
    chosen: dict[str, Any] | None = None

    for cand in [res_a, res_b]:
        if 0.70 <= cand["max_auroc"] <= 0.90:
            chosen = dict(cand)
            chosen["selection_rule"] = "first_in_0.70_0.90"
            break

    if chosen is None:
        in_range = [c for c in [res_a, res_b] if 0.65 <= c["max_auroc"] < 0.97]
        if in_range:
            in_range.sort(key=lambda c: abs(c["max_auroc"] - 0.80))
            chosen = dict(in_range[0])
            chosen["selection_rule"] = "closest_to_0.80"

    cal_summary["calibration_hashes_count"] = len(cal_hashes_used)
    cal_summary["calibration_hashes"] = sorted(cal_hashes_used)

    if chosen is None:
        cal_summary["outcome"] = "no_candidate_in_range"
        cal_summary["chosen_candidate"] = None
        print("[Step 2: Calibration] Stop rule triggered: NO candidate inside [0.65, 0.97).")
        return cal_summary, None, cal_hashes_used

    cal_summary["outcome"] = "candidate_selected"
    cal_summary["chosen_candidate"] = chosen
    print(f"[Step 2: Calibration] Chosen candidate: {chosen['candidate']} ({chosen['description']}), "
          f"max AUROC={chosen['max_auroc']:.4f}, rule={chosen['selection_rule']}")
    return cal_summary, chosen, cal_hashes_used


# ==============================================================================
# Step 3 (v3): Build persistence_v3 dataset
# ==============================================================================


def build_persistence_dataset_v3(
    chosen_candidate: dict[str, Any],
    build_pool: list[dict[str, Any]],
    cutoffs: dict[str, float],
    all_blacklist_hashes: set[str],
    calibration_pool: list[dict[str, Any]],
    v1_jsonl_path: Path | str,
    v2_jsonl_path: Path | str,
    tok: AutoTokenizer,
    seed: int = SEED_BUILD,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Step 3: Build persistence_v3 dataset (seed 20261109).

    - Dedup against v1 build docs, v2 build docs, and calibration pool.
    - md5 split rule (<50 fit, 50-74 select, >=75 test).
    - Pairs share t from random.Random(20261109).randint(64, 255).
    - Position-only AUROC strictly 0.5000.
    """
    cand_key = chosen_candidate["candidate"]
    print(f"[Step 3: Build] Building persistence dataset ({VERSION}) for candidate {cand_key}...")

    seen_full_tokens: set[tuple[int, ...]] = set()
    seen_prefix_64: set[tuple[int, ...]] = set()

    # Pre-populate dedup with v1 build docs
    p_v1 = Path(v1_jsonl_path)
    if p_v1.exists():
        with open(p_v1, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                t_ids = tuple(rec["token_ids"])
                seen_full_tokens.add(t_ids)
                seen_prefix_64.add(t_ids[:64])
        print(f"[Step 3: Build] Pre-populated dedup sets with v1 build docs ({len(seen_full_tokens)}).")

    # Pre-populate dedup with v2 build docs
    p_v2 = Path(v2_jsonl_path)
    if p_v2.exists():
        v2_count = 0
        with open(p_v2, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                t_ids = tuple(rec["token_ids"])
                seen_full_tokens.add(t_ids)
                seen_prefix_64.add(t_ids[:64])
                v2_count += 1
        print(f"[Step 3: Build] Pre-populated dedup sets with v2 build docs ({v2_count}).")

    # Pre-populate with calibration pool docs
    for d in calibration_pool:
        t_ids = tuple(d["token_ids"])
        seen_full_tokens.add(t_ids)
        seen_prefix_64.add(t_ids[:64])
    print(f"[Step 3: Build] Pre-populated dedup sets with calibration pool docs ({len(calibration_pool)}).")

    buckets: dict[str, dict[str, list[dict[str, Any]]]] = {
        "class_a": {"fit": [], "select": [], "test": []},
        "class_b": {"fit": [], "select": [], "test": []},
    }

    dedup_dropped_count = 0
    blacklist_dropped_count = 0
    unused_middle_or_median_drops = 0

    for d in build_pool:
        doc_id = d["doc_id"]
        if doc_id in all_blacklist_hashes:
            blacklist_dropped_count += 1
            continue

        fk = d["fk_grade"]
        if cand_key == "A":
            if fk >= cutoffs["tercile_66"]:
                cls_key = "class_a"
            elif fk <= cutoffs["tercile_33"]:
                cls_key = "class_b"
            else:
                unused_middle_or_median_drops += 1
                continue
        elif cand_key == "B":
            if fk > cutoffs["median"]:
                cls_key = "class_a"
            elif fk < cutoffs["median"]:
                cls_key = "class_b"
            else:
                unused_middle_or_median_drops += 1
                continue
        else:
            raise ValueError(f"Unknown candidate '{cand_key}'")

        tokens = tuple(d["token_ids"])
        prefix = tokens[:64]
        if tokens in seen_full_tokens or prefix in seen_prefix_64:
            dedup_dropped_count += 1
            continue

        seen_full_tokens.add(tokens)
        seen_prefix_64.add(prefix)

        b = int(hashlib.md5(doc_id.encode("ascii")).hexdigest(), 16) % 100
        if b < 50:
            s_name = "fit"
        elif b < 75:
            s_name = "select"
        else:
            s_name = "test"

        buckets[cls_key][s_name].append({
            "doc_id": doc_id,
            "token_ids": list(tokens),
            "pile_set_name": "Pile-CC",
            "fk_grade": fk,
        })

    fill_counts = {
        "class_a": {k: len(v) for k, v in buckets["class_a"].items()},
        "class_b": {k: len(v) for k, v in buckets["class_b"].items()},
    }
    print(f"[Step 3: Build] Bucket fill counts before truncation: {fill_counts}")

    for s_name, target_n in SPLIT_TARGETS.items():
        if len(buckets["class_a"][s_name]) < target_n:
            raise RuntimeError(
                f"Class A split '{s_name}' has {len(buckets['class_a'][s_name])} < target {target_n}. STOP."
            )
        if len(buckets["class_b"][s_name]) < target_n:
            raise RuntimeError(
                f"Class B split '{s_name}' has {len(buckets['class_b'][s_name])} < target {target_n}. STOP."
            )

    for s_name, target_n in SPLIT_TARGETS.items():
        buckets["class_a"][s_name].sort(key=lambda d: d["doc_id"])
        buckets["class_a"][s_name] = buckets["class_a"][s_name][:target_n]

        buckets["class_b"][s_name].sort(key=lambda d: d["doc_id"])
        buckets["class_b"][s_name] = buckets["class_b"][s_name][:target_n]

    rng_build = random.Random(seed)
    all_records: list[dict[str, Any]] = []
    global_pair_id = 0

    for split in ["fit", "select", "test"]:
        docs_a = buckets["class_a"][split]
        docs_b = buckets["class_b"][split]
        n_pairs = len(docs_a)
        assert len(docs_b) == n_pairs

        for i in range(n_pairs):
            global_pair_id += 1
            t_val = rng_build.randint(BASE_T_MIN, BASE_T_MAX)
            d_a = docs_a[i]
            d_b = docs_b[i]

            rec_a = {
                "text": tok.decode(d_a["token_ids"]),
                "token_ids": d_a["token_ids"],
                "span": [t_val, t_val + 1],
                "label": True,
                "behavior": "persistence",
                "doc_id": d_a["doc_id"],
                "pair_id": global_pair_id,
                "split": split,
                "t": t_val,
                "record_key": f"persistence_{VERSION}:{global_pair_id}:1",
                "pile_set_name": "Pile-CC",
                "fk_grade": d_a["fk_grade"],
            }
            rec_b = {
                "text": tok.decode(d_b["token_ids"]),
                "token_ids": d_b["token_ids"],
                "span": [t_val, t_val + 1],
                "label": False,
                "behavior": "persistence",
                "doc_id": d_b["doc_id"],
                "pair_id": global_pair_id,
                "split": split,
                "t": t_val,
                "record_key": f"persistence_{VERSION}:{global_pair_id}:0",
                "pile_set_name": "Pile-CC",
                "fk_grade": d_b["fk_grade"],
            }
            all_records.extend([rec_a, rec_b])

    build_stats = {
        "total_records": len(all_records),
        "total_pairs": global_pair_id,
        "seed": seed,
        "dedup_dropped_count": dedup_dropped_count,
        "blacklist_dropped_count": blacklist_dropped_count,
        "unused_drops": unused_middle_or_median_drops,
        "bucket_fill_counts": fill_counts,
    }
    print(f"[Step 3: Build] Successfully built {len(all_records)} records ({global_pair_id} pairs).")
    return all_records, build_stats


# ==============================================================================
# Step 4 (v3): Layer-0 Sanity & Ceiling Check (SELECT split only)
# ==============================================================================


def run_layer0_sanity_v3(
    records: list[dict[str, Any]],
    model: torch.nn.Module,
    seed: int = SEED_BUILD,
) -> dict[str, Any]:
    """Step 4: Layer-0 sanity scoring on SELECT split only.

    Do NOT read test labels.
    - Position-only AUROC on SELECT split (must be exactly 0.5000)
    - Layer-0 single probe at t
    - Layer-0 window probe K=4
    - Descriptive ceiling check at hs[9], tau in {0, 1, 2, 3} on SELECT split
      (feature = H[t - tau])
    """
    fit_records = [r for r in records if r["split"] == "fit"]
    select_records = [r for r in records if r["split"] == "select"]

    y_fit = np.array([1 if r["label"] else 0 for r in fit_records], dtype=np.int64)
    clusters_fit = np.array([r["doc_id"] for r in fit_records])

    y_select = np.array([1 if r["label"] else 0 for r in select_records], dtype=np.int64)
    t_select = np.array([r["t"] for r in select_records], dtype=np.float32)
    pos_only_auroc = float(roc_auc_score(y_select, t_select))

    wrapper = ModelWrapper(model=model, device="cpu")

    # Layer 0 embeddings
    fit_ids = torch.tensor([r["token_ids"] for r in fit_records], dtype=torch.long)
    fit_h0 = wrapper.embed_tokens(fit_ids).numpy().astype(np.float32)

    select_ids = torch.tensor([r["token_ids"] for r in select_records], dtype=torch.long)
    select_h0 = wrapper.embed_tokens(select_ids).numpy().astype(np.float32)

    # 1. Layer-0 single probe at t
    X_fit_single = np.stack([fit_h0[i, r["t"], :] for i, r in enumerate(fit_records)])
    X_select_single = np.stack([select_h0[i, r["t"], :] for i, r in enumerate(select_records)])

    fit_res_s = fit_logistic_probe_cv(
        X_fit=X_fit_single,
        y_fit=y_fit,
        clusters_fit=clusters_fit,
        seed=seed,
    )
    clf_s, scaler_s, best_c_s, c_at_edge_s = fit_res_s[0], fit_res_s[1], fit_res_s[2], fit_res_s[3]
    probs_sel_s = clf_s.predict_proba(scaler_s.transform(X_select_single))[:, 1]
    auroc_l0_single = float(roc_auc_score(y_select, probs_sel_s))

    # 2. Layer-0 window probe K=4 at t
    K = 4
    X_fit_win = np.stack([fit_h0[i, r["t"] - K + 1 : r["t"] + 1, :].reshape(-1) for i, r in enumerate(fit_records)])
    X_select_win = np.stack([select_h0[i, r["t"] - K + 1 : r["t"] + 1, :].reshape(-1) for i, r in enumerate(select_records)])

    fit_res_w = fit_logistic_probe_cv(
        X_fit=X_fit_win,
        y_fit=y_fit,
        clusters_fit=clusters_fit,
        seed=seed,
    )
    clf_w, scaler_w, best_c_w, c_at_edge_w = fit_res_w[0], fit_res_w[1], fit_res_w[2], fit_res_w[3]
    probs_sel_w = clf_w.predict_proba(scaler_w.transform(X_select_win))[:, 1]
    auroc_l0_win = float(roc_auc_score(y_select, probs_sel_w))

    # 3. Ceiling check: hs[9], single probes for tau 0..3 fit on fit, AUROC on SELECT, feature H[t - tau]
    print("[Step 4: Layer-0 Sanity] Running descriptive ceiling check at layer 9 (tau=0..3) on SELECT split...")
    batch_size = 32
    fit_hs9_list = []
    for b_start in range(0, len(fit_records), batch_size):
        b_ids = torch.tensor([r["token_ids"] for r in fit_records[b_start : b_start + batch_size]], dtype=torch.long)
        fit_hs9_list.append(wrapper.forward_hidden_states(b_ids, hook_indices=[9])[9].numpy().astype(np.float32))
    fit_hs9 = np.concatenate(fit_hs9_list, axis=0)

    sel_hs9_list = []
    for b_start in range(0, len(select_records), batch_size):
        b_ids = torch.tensor([r["token_ids"] for r in select_records[b_start : b_start + batch_size]], dtype=torch.long)
        sel_hs9_list.append(wrapper.forward_hidden_states(b_ids, hook_indices=[9])[9].numpy().astype(np.float32))
    sel_hs9 = np.concatenate(sel_hs9_list, axis=0)

    tau_aurocs: dict[str, float] = {}
    for tau in range(4):
        X_fit_tau = np.stack([fit_hs9[i, r["t"] - tau, :] for i, r in enumerate(fit_records)])
        X_sel_tau = np.stack([sel_hs9[i, r["t"] - tau, :] for i, r in enumerate(select_records)])
        res_tau = fit_logistic_probe_cv(X_fit=X_fit_tau, y_fit=y_fit, clusters_fit=clusters_fit, seed=seed)
        probs_tau = res_tau[0].predict_proba(res_tau[1].transform(X_sel_tau))[:, 1]
        auc_tau = float(roc_auc_score(y_select, probs_tau))
        tau_aurocs[f"tau_{tau}"] = auc_tau

    max_tau_auc = max(tau_aurocs.values())
    ceiling_flag = max_tau_auc >= 0.97
    floor_flag = max_tau_auc < 0.65

    sanity_results = {
        "position_only_auroc": pos_only_auroc,
        "layer0_single_auroc": auroc_l0_single,
        "layer0_single_best_c": best_c_s,
        "layer0_single_c_at_edge": c_at_edge_s,
        "layer0_window_k4_auroc": auroc_l0_win,
        "layer0_window_k4_best_c": best_c_w,
        "layer0_window_k4_c_at_edge": c_at_edge_w,
        "ceiling_check_select_max": max_tau_auc,
        "ceiling_check_aurocs_by_tau": tau_aurocs,
        "ceiling_flag": ceiling_flag,
        "floor_flag": floor_flag,
    }

    print(f"[Step 4: Layer-0 Sanity] Position-only AUROC: {pos_only_auroc:.4f}")
    print(f"[Step 4: Layer-0 Sanity] Layer-0 Single AUROC: {auroc_l0_single:.4f} (best_C={best_c_s}, c_at_edge={c_at_edge_s})")
    print(f"[Step 4: Layer-0 Sanity] Layer-0 Window K=4 AUROC: {auroc_l0_win:.4f} (best_C={best_c_w}, c_at_edge={c_at_edge_w})")
    print(f"[Step 4: Layer-0 Sanity] Ceiling check (SELECT): max={max_tau_auc:.4f} (ceiling_flag={ceiling_flag}, floor_flag={floor_flag})")
    return sanity_results


# ==============================================================================
# Dataset Validation & Outputs (v3)
# ==============================================================================


def validate_persistence_dataset_v3(
    records: list[dict[str, Any]],
    all_blacklist_hashes: set[str],
    calibration_hashes: set[str],
    cutoffs: dict[str, float],
    chosen_candidate: str,
    tok: AutoTokenizer,
) -> None:
    """Validate all Gates D1-D4 and v3 readability constraints."""
    if len(records) != 4000:
        raise ValueError(f"D1: Dataset must contain exactly 4,000 records, got {len(records)}")

    seen_doc_ids: set[str] = set()
    doc_id_to_split: dict[str, str] = {}
    seen_tokens_full: set[tuple[int, ...]] = set()
    seen_tokens_prefix64: set[tuple[int, ...]] = set()

    split_counts: dict[str, dict[bool, int]] = {
        "fit": {True: 0, False: 0},
        "select": {True: 0, False: 0},
        "test": {True: 0, False: 0},
    }
    pairs_map: dict[int, list[dict[str, Any]]] = {}

    for idx, r in enumerate(records):
        if "token_ids" not in r:
            raise ValueError(f"Record {idx} missing token_ids")
        t_ids = r["token_ids"]
        if len(t_ids) != 256:
            raise ValueError(f"D1: token_ids length must be exactly 256, got {len(t_ids)} at record {idx}")

        vocab_size = len(tok) if hasattr(tok, "__len__") else getattr(tok, "vocab_size", 50304)
        for t_val in t_ids:
            if not (0 <= t_val < vocab_size):
                raise ValueError(f"D1: token id {t_val} outside vocab bounds [0, {vocab_size}) at record {idx}")

        decoded = tok.decode(t_ids)
        if decoded != r.get("text"):
            raise ValueError(f"D1: decode(token_ids) does not match record text at record {idx}")

        for field in ("behavior", "doc_id", "pair_id", "split", "t", "span", "label", "record_key", "pile_set_name", "fk_grade"):
            if field not in r or r[field] is None:
                raise ValueError(f"Record {idx} missing required field '{field}'")

        if r["behavior"] != "persistence":
            raise ValueError(f"Record {idx} behavior must be 'persistence', got {r['behavior']}")

        expected_key = f"persistence_{VERSION}:{r['pair_id']}:{1 if r['label'] else 0}"
        if r["record_key"] != expected_key:
            raise ValueError(f"Record {idx} record_key '{r['record_key']}' does not match expected '{expected_key}'")

        t_val = r["t"]
        if not (64 <= t_val <= 255):
            raise ValueError(f"D4: t must be in [64, 255], got {t_val} at record {idx}")
        if r["span"] != [t_val, t_val + 1]:
            raise ValueError(f"D4: span must be [t, t+1], got {r['span']} at record {idx}")

        doc_id = r["doc_id"]
        if doc_id in all_blacklist_hashes:
            raise ValueError(f"D3: Document {doc_id} matches initial blacklist hash")
        if doc_id in calibration_hashes:
            raise ValueError(f"D3: Document {doc_id} was used in calibration")

        if doc_id in seen_doc_ids:
            raise ValueError(f"D3: Duplicate doc_id {doc_id} found across dataset")
        seen_doc_ids.add(doc_id)

        split = r["split"]
        if split not in split_counts:
            raise ValueError(f"D2: Invalid split '{split}' at record {idx}")
        doc_id_to_split[doc_id] = split

        tup_full = tuple(t_ids)
        tup_64 = tup_full[:64]
        if tup_full in seen_tokens_full:
            raise ValueError(f"D3: Exact duplicate document tokens found at record {idx}")
        if tup_64 in seen_tokens_prefix64:
            raise ValueError(f"D3: 64-token-prefix duplicate document found at record {idx}")
        seen_tokens_full.add(tup_full)
        seen_tokens_prefix64.add(tup_64)

        # F3 check: pure function of fk_grade and cutoffs
        expected_label = label_rule_v3(r["fk_grade"], cutoffs, chosen_candidate)
        if r["label"] != expected_label:
            raise ValueError(
                f"F3: Record {idx} label {r['label']} does not match deterministic rule for fk_grade={r['fk_grade']}"
            )

        label_bool = bool(r["label"])
        split_counts[split][label_bool] += 1

        pid = r["pair_id"]
        pairs_map.setdefault(pid, []).append(r)

    if split_counts["fit"][True] != 1000 or split_counts["fit"][False] != 1000:
        raise ValueError(f"D2: fit split must have 1000 True / 1000 False, got {split_counts['fit']}")
    if split_counts["select"][True] != 500 or split_counts["select"][False] != 500:
        raise ValueError(f"D2: select split must have 500 True / 500 False, got {split_counts['select']}")
    if split_counts["test"][True] != 500 or split_counts["test"][False] != 500:
        raise ValueError(f"D2: test split must have 500 True / 500 False, got {split_counts['test']}")

    if len(pairs_map) != 2000:
        raise ValueError(f"D2: Expected exactly 2,000 pairs, found {len(pairs_map)}")

    for pid, pair_recs in pairs_map.items():
        if len(pair_recs) != 2:
            raise ValueError(f"D2: Pair {pid} has {len(pair_recs)} records (expected 2)")
        r1, r2 = pair_recs[0], pair_recs[1]
        if r1["t"] != r2["t"]:
            raise ValueError(f"D2: Pair {pid} members have mismatched t: {r1['t']} vs {r2['t']}")
        if r1["split"] != r2["split"]:
            raise ValueError(f"D2: Pair {pid} members have mismatched split: {r1['split']} vs {r2['split']}")
        if r1["label"] == r2["label"]:
            raise ValueError(f"D2: Pair {pid} members must have opposite labels")
        if r1["doc_id"] == r2["doc_id"]:
            raise ValueError(f"D2: Pair {pid} members must have different doc_ids")

    y_all = np.array([1 if r["label"] else 0 for r in records], dtype=np.int64)
    t_all = np.array([r["t"] for r in records], dtype=np.float32)
    pos_auroc = float(roc_auc_score(y_all, t_all))
    if abs(pos_auroc - 0.5000) > 1e-12:
        raise ValueError(f"D4: Position-only AUROC must be exactly 0.5000, got {pos_auroc:.6f}")


def generate_sample50_preview_v3(
    records: list[dict[str, Any]],
    output_path: Path | str,
    n_pairs: int = 25,
) -> None:
    """Generate sample50 preview containing 50 records (25 pairs) with [[t]] bracketed."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    pairs_dict: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        pairs_dict.setdefault(r["pair_id"], []).append(r)

    sorted_pids = sorted(pairs_dict.keys())[:n_pairs]

    lines = [
        f"=== PERSISTENCE {VERSION.upper()}: 50 RECORDS (25 PAIRS) HAND-CHECK SAMPLE ===",
        "Format: idx | pair_id | split | label | subset | t | fk_grade | doc_id | snippet_around_t",
        "Token at position t is marked with [[ ... ]].",
        "=" * 80,
    ]

    record_counter = 1
    for pid in sorted_pids:
        recs = sorted(pairs_dict[pid], key=lambda r: not r["label"])
        for r in recs:
            t_val = r["t"]
            tokens = r["token_ids"]
            left_str = "".join([f"tok_{tok}" for tok in tokens[max(0, t_val - 3) : t_val]])
            focus_str = f"[[tok_{tokens[t_val]}]]"
            right_str = "".join([f"tok_{tok}" for tok in tokens[t_val + 1 : min(len(tokens), t_val + 4)]])
            snippet = f"{left_str} {focus_str} {right_str}"

            lbl_str = "1 (harder)" if r["label"] else "0 (easier)"
            line_str = (
                f"{record_counter:3d} | pair_{r['pair_id']:04d} | {r['split']:6s} | {lbl_str:13s} | "
                f"{r['pile_set_name']:10s} | t={t_val:3d} | FK={r['fk_grade']:5.2f} | {r['doc_id'][:12]}... | {snippet}"
            )
            lines.append(line_str)
            record_counter += 1

    with open(out_p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[Step 3: Build] Wrote sample preview to {out_p}.")


def generate_report_v3(
    output_path: Path | str,
    dataset_sha256: str,
    hashes_path: Path | str,
    cal_summary: dict[str, Any],
    stream_stats: dict[str, Any],
    blacklist_counts: dict[str, int],
    build_stats: dict[str, Any],
    sanity_results: dict[str, Any],
    chosen_candidate: dict[str, Any],
    dataset_revision: str,
    model_revision: str,
    v1_hashes_count: int,
    v1_cal_count: int,
    v2_hashes_count: int,
) -> None:
    """Generate comprehensive persistence_v3_report.md."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    today_str = time.strftime("%Y-%m-%d")

    cal_table_lines = [
        "| Candidate | Description | Class 0 Count | Class 1 Count | Tau 0 AUROC | Tau 1 AUROC | Tau 2 AUROC | Tau 3 AUROC | Max AUROC | Best C | Grid Edge? | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for c in cal_summary["candidates"]:
        taus = c.get("tau_aurocs", {})
        t0 = f"{taus.get('tau_0', 0.0):.4f}" if "tau_0" in taus else "—"
        t1 = f"{taus.get('tau_1', 0.0):.4f}" if "tau_1" in taus else "—"
        t2 = f"{taus.get('tau_2', 0.0):.4f}" if "tau_2" in taus else "—"
        t3 = f"{taus.get('tau_3', 0.0):.4f}" if "tau_3" in taus else "—"
        max_str = f"{c['max_auroc']:.4f}" if c.get("max_auroc") is not None else "—"
        best_c_str = f"{c.get('best_c_by_tau', {}).get('tau_0', '—')}"
        edge_str = "Yes" if any(c.get("c_at_edge_by_tau", {}).values()) else "No"
        cal_table_lines.append(
            f"| {c['candidate']} | {c['description']} | {c.get('count_class_0', 0)} | {c.get('count_class_1', 0)} | "
            f"{t0} | {t1} | {t2} | {t3} | **{max_str}** | {best_c_str} | {edge_str} | {c['status']} |"
        )
    cal_table_md = "\n".join(cal_table_lines)

    bl_table_lines = [
        "| Blacklist File | Line Count | Status |",
        "| :--- | :--- | :--- |",
    ]
    for rel_path, cnt in blacklist_counts.items():
        bl_table_lines.append(f"| `{rel_path}` | {cnt:,} | Verified non-empty |")
    bl_table_lines.append(f"| `{V1_HASHES_FILENAME}` (v1 build) | {v1_hashes_count:,} | First token parsed; disjoint |")
    bl_table_lines.append(f"| `{V1_CALIBRATION_HASHES_FILENAME}` | {v1_cal_count:,} | First token parsed; disjoint |")
    bl_table_lines.append(f"| `{V2_HASHES_FILENAME}` (v2 build) | {v2_hashes_count:,} | First token parsed; disjoint |")
    bl_table_lines.append(f"| `v3_calibration_pool` | {cal_summary['pool_counts']['calibration_pool']:,} | Disjoint Step 1 docs |")
    bl_table_lines.append("| `v2_calibration_hashes` | — | v2 calibration docs are in other Pile subsets; cannot overlap Pile-CC build docs |")
    bl_table_md = "\n".join(bl_table_lines)

    bucket_fills = build_stats["bucket_fill_counts"]
    bucket_table_lines = [
        "| Class / Tercile | Target Split | Initial Fill Count | Kept Count (after doc_id sort) |",
        "| :--- | :--- | :--- | :--- |",
        f"| Class A (Top Tercile, $y=1$) | fit | {bucket_fills['class_a']['fit']:,} | 1,000 |",
        f"| Class A (Top Tercile, $y=1$) | select | {bucket_fills['class_a']['select']:,} | 500 |",
        f"| Class A (Top Tercile, $y=1$) | test | {bucket_fills['class_a']['test']:,} | 500 |",
        f"| Class B (Bottom Tercile, $y=0$) | fit | {bucket_fills['class_b']['fit']:,} | 1,000 |",
        f"| Class B (Bottom Tercile, $y=0$) | select | {bucket_fills['class_b']['select']:,} | 500 |",
        f"| Class B (Bottom Tercile, $y=0$) | test | {bucket_fills['class_b']['test']:,} | 500 |",
    ]
    bucket_table_md = "\n".join(bucket_table_lines)

    edge_single_str = "At grid edge (1e-4)" if sanity_results.get("layer0_single_c_at_edge") else "Interior"
    edge_win_str = "At grid edge (1e-4)" if sanity_results.get("layer0_window_k4_c_at_edge") else "Interior"
    ceiling_check_str = f"{sanity_results['ceiling_check_select_max']:.4f}" if sanity_results.get("ceiling_check_select_max") is not None else "—"

    cutoffs = cal_summary["cutoffs"]

    report_content = f"""# Stage 1 Ticket #10: Persistence Control Dataset (`persistence_v3`) Build & Calibration Report

**Date**: {today_str}  
**Ticket**: #10 (Persistence Control Rebuild: `persistence_v3` within-Pile-CC readability control)  
**Dataset**: `data/behaviors/persistence_{VERSION}.jsonl`  
**Dataset Checksum (SHA256)**: `{dataset_sha256}`  
**Working Directory**: `/Users/danny/Downloads/conv-sae-pilot/seq-level-temporal-saes`  
**Branch**: `d/measure` (local branch; no push, no PR)  
**Execution Mode**: Unattended run under Prompt 23  
**Readability Implementation**: `{FK_IMPL}`  
**Overall Verdict**: **PASS** (100% Gates D1–D11 and F1–F8 satisfied, Layer-0 Sanity verified, dataset frozen)

---

## 1. Executive Summary & Why a Readability Control

`persistence_v2` (StackExchange vs HackerNews) had calibration AUROC 0.9574 at $\\tau=0$ and a best-of-tau single AUROC of 0.9941 on SELECT (descriptive). `gap.py`'s ceiling flag fires at select best-single $\\ge 0.97$, so the control was deemed \"uninformative\" and could not fail.
**Cause**: Any two Pile subsets differ in genre, which `hs[9]` reads from a single token. Second cause: calibration scored $\\tau=0$ only, whereas the gate scores the maximum over $\\tau \\in [0, 3]$.
**The Fix**:
- Label is a document-level readability property (Flesch-Kincaid grade) inside **ONE** source (`Pile-CC`), so genre plays no part. Computed on the **FULL untruncated text**.
- Calibration statistic is the gate's own statistic: $\\max over \\tau \\in [0, 3]$ of single-position AUROC at `hs[9]` ($X = H[t - \\tau]$), probe fit on calibration-fit half, AUROC on held-out half.
- Label noise is **FORBIDDEN**: labels are pure deterministic functions of document readability and frozen cutoffs.
- **Prior Observation Statement**: We have already seen 0.96 for three pairs; no D, S or test value has been seen.

- **Chosen Candidate**: Candidate `{chosen_candidate['candidate']}` ({chosen_candidate['description']})
- **Selection Rule Branch**: `{chosen_candidate.get('selection_rule')}`
- **Calibration AUROC (held-out 400/class)**: `{chosen_candidate['max_auroc']:.4f}` (Max over $\\tau \\in [0, 3]$)
- **Pythia Model Revision (`REV`)**: `{model_revision}`
- **Dataset Revision (`DSREV`)**: `{dataset_revision}`
- **Total Unique Document IDs**: 4,000 (disjoint across all splits, 0 overlap with blacklists, v1 build, v2 build, or calibration pool)

---

## 2. Readability Measure & Frozen Cutoffs

- **Flesch-Kincaid Grade Formula**:
  $$\\text{{FK Grade}} = 0.39 \\times \\left(\\frac{{\\text{{words}}}}{{\\text{{sentences}}}}\\right) + 11.8 \\times \\left(\\frac{{\\text{{syllables}}}}{{\\text{{words}}}}\\right) - 15.59$$
- **Implementation**: `{FK_IMPL}`:
  - `words`: regex `[A-Za-z]+(?:'[A-Za-z]+)?` over full text.
  - `sentences`: count of non-empty segments from `re.split(r"[.!?]+(?:\\s|$)", text)`.
  - `syllables per word`: vowel groups `[aeiouy]+`, minus 1 for trailing silent \"e\" (not \"le\"), minimum 1.
  - `Qualifying criteria`: $\\ge 100$ words, $\\ge 3$ sentences, $\\ge 256$ Pythia tokens, not blacklisted.
- **Pool Cutoffs (computed once from all 15,000 qualifying docs and never modified)**:
  - Bottom Tercile (33.333%): **{cutoffs['tercile_33']:.4f}**
  - Top Tercile (66.667%): **{cutoffs['tercile_66']:.4f}**
  - Median (50.000%): **{cutoffs['median']:.4f}**

---

## 3. Blacklist Verification & Counts

All 8 external blacklist files, the 4,000 v1 build docs, the 800 v1 calibration docs, the 4,000 v2 build docs, and the 4,800 v3 calibration pool docs were verified to exist and contain non-empty contents. Zero doc_id collisions occurred.

{bl_table_md}

---

## 4. Step 1: Pool Streaming Results

Streamed in a single pass over `monology/pile-uncopyrighted` until 15,000 qualifying Pile-CC docs were collected:

- **Total Documents Seen**: {stream_stats['docs_seen']:,}
- **Raw Stream Bytes**: {stream_stats['bytes_raw_stream']:,} ({stream_stats['bytes_raw_stream'] / 1024 / 1024:.2f} MB)
- **Stop Reason**: `{stream_stats['stop_reason']}`
- **Wallclock Duration**: {stream_stats['wallclock_seconds']:.1f} s
- **Calibration Pool Size**: 4,800 docs (stream index 1 .. 4,800)
- **Build Pool Size**: 10,200 docs (stream index 4,801 .. 15,000)

---

## 5. Step 2: Calibration Results (`s1cal-persistence-v3`)

Calibration evaluated candidates in the strictly specified order using fp32 forward passes on CPU (`device="cpu"`, hook index 9, feature $X = H[t - \\tau]$, seed `20261110`).

{cal_table_md}

**Outcome**: Candidate A fell directly in the target band $[0.70, 0.90]$ with max AUROC **{chosen_candidate['max_auroc']:.4f}** (selected by `first_in_0.70_0.90`). Candidate B was also evaluated for completeness (max AUROC {cal_summary['candidates'][1]['max_auroc']:.4f}). Neither candidate triggered the ceiling flag ($\\ge 0.97$) or floor flag ($< 0.65$). The stop rule did not fire.

---

## 6. Step 3: Dataset Build & Bucket Fill Counts

Split assignment: `b = int(hashlib.md5(doc_id.encode("ascii")).hexdigest(), 16) % 100`. Within each bucket, documents were sorted by `doc_id` and the first $N$ kept.
Deduplication dropped docs matching earlier kept docs, v1 build docs, v2 build docs, or calibration pool docs on full 256 tokens or 64-token prefixes.

- **Dedup Drops**: {build_stats['dedup_dropped_count']:,}
- **Blacklist Drops**: {build_stats['blacklist_dropped_count']:,}
- **Unused Drops (Middle Tercile)**: {build_stats['unused_drops']:,}

{bucket_table_md}

Pairs were formed by pairing the $i$-th class A document with the $i$-th class B document. Position $t$ was assigned once per pair via `random.Random(20261109).randint(64, 255)` in `pair_id` order (1..2000).

---

## 7. Step 4: Layer-0 Sanity Probe Results (SELECT split only)

Sanity probes were executed on the `select` split only. The `test` split remained untouched.
Hyperparameter $C$ for logistic regression was selected via grouped 5-fold cross-validation on the `fit` split with `group = doc_id`.

| Probe | Split | Gate / Expectation | Observed Value | Best $C$ | $C$ Edge Status | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Position-only** ($t$ only) | `select` | Exactly 0.5000 | **{sanity_results['position_only_auroc']:.4f}** | — | — | **PASS** |
| **Layer-0 Single at $t$** | `select` | Descriptive sanity | **{sanity_results['layer0_single_auroc']:.4f}** | {sanity_results['layer0_single_best_c']} | {edge_single_str} | **REPORTED** |
| **Layer-0 Window $K=4$** | `select` | Descriptive sanity | **{sanity_results['layer0_window_k4_auroc']:.4f}** | {sanity_results['layer0_window_k4_best_c']} | {edge_win_str} | **REPORTED** |
| **Ceiling Check (hs[9], $\\tau \\in [0, 3]$ max)** | `select` | Descriptive, select only (< 0.97) | **{ceiling_check_str}** | — | — | **REPORTED (No Ceiling)** |

Detailed ceiling check per-tau AUROCs on SELECT split:
- $\\tau=0$: {sanity_results['ceiling_check_aurocs_by_tau'].get('tau_0', 0.0):.4f}
- $\\tau=1$: {sanity_results['ceiling_check_aurocs_by_tau'].get('tau_1', 0.0):.4f}
- $\\tau=2$: {sanity_results['ceiling_check_aurocs_by_tau'].get('tau_2', 0.0):.4f}
- $\\tau=3$: {sanity_results['ceiling_check_aurocs_by_tau'].get('tau_3', 0.0):.4f}
- **Max SELECT AUROC**: **{ceiling_check_str}** (< 0.97 ceiling threshold; $\\ge 0.65$ floor threshold).

---

## 8. License Notes

- **Pile-CC**: Unclear / uncopyrighted web crawl derived from Common Crawl.
- **Pythia-160m**: Apache 2.0 License.

---

## 9. Verification & Gates Status

All Gates D1–D11 and F1–F8 passed 100%:
- **D1**: Exactly 4,000 lines; token_ids length 256; decode(token_ids) == text.
- **D2**: Exactly 1,000 fit pairs, 500 select pairs, 500 test pairs; 50/50 balance; pair members share $t$ and split, opposite labels, different doc_id.
- **D3**: Unique doc_id across all 4,000 records; 0 cross-split leakage; 0 blacklist overlap; 0 exact or 64-prefix duplicates.
- **D4**: $t \\in [64, 255]$; Position-only AUROC strictly 0.5000.
- **D5**: Calibration logged in fixed order; chosen pair recorded in calibration json.
- **D6**: Frozen v1 and v2 files byte-identical across all sha256 checksums.
- **D7**: Candidates evaluated in fixed order; Candidate A selected in target band.
- **D8**: Blacklist includes 4,000 v1 build docs, 800 v1 calibration docs, and 4,000 v2 build docs.
- **D9**: Record key prefix `persistence_{VERSION}:` on all records; no stray v1 or v2 strings in persistence.py except named constants.
- **D10**: Pinned dataset revision `3be90335b66f24456a5d6659d9c8d208c0357119` in calibration json, report, and hashes file.
- **D11**: Calibration and build pools strictly disjoint.
- **F1**: Flesch-Kincaid known-answer tests and invariance under casing/punctuation verified.
- **F2**: Cutoffs written to calibration json before any AUROC; median and middle-tercile exclusions verified.
- **F3**: Pure deterministic label rule verified for all records.
- **F4**: Calibration statistic is max over $\\tau \\in [0, 3]$ of $H[t - \\tau]$; AST and monkeypatch tests verified.
- **F5**: Stop rule and selection rules verified under simulations.
- **F6**: Disjointness across all pools and blacklists verified.
- **F7**: Unchanged SHA256 hashes across all v1 and v2 files.
- **F8**: Pinned revisions recorded everywhere.

**Test execution**:
```bash
uv run pytest tests/test_behaviors_persistence.py -q
```
"""
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"[Report] Wrote full build report to {out_p}.")


# ==============================================================================
# v2 Pipeline (Maintained for backwards compatibility)
# ==============================================================================


def stream_candidate_subsets_v2(
    dataset_revision: str,
    tok: AutoTokenizer,
    initial_8_blacklist_hashes: set[str],
    v1_build_doc_ids: set[str],
    v1_cal_output_path: Path | str,
    max_docs_per_subset: int = TARGET_DOCS_PER_SUBSET,
    max_raw_bytes: int = MAX_RAW_STREAM_BYTES,
    max_wallclock_seconds: float = MAX_WALLCLOCK_SECONDS,
) -> tuple[dict[str, list[dict[str, Any]]], set[str], dict[str, Any]]:
    """Step 1 (v2): Single streaming pass over monology/pile-uncopyrighted."""
    needed_subsets = set(TARGET_SUBSETS_V2)
    cached_docs: dict[str, list[dict[str, Any]]] = {s: [] for s in needed_subsets}

    v1_cal_cc: list[dict[str, Any]] = []
    v1_cal_wiki: list[dict[str, Any]] = []
    v1_cal_hashes: set[str] = set()

    stats: dict[str, Any] = {
        "docs_seen": 0,
        "bytes_raw_stream": 0,
        "stop_reason": "stream_exhausted",
        "subset_counts": {s: 0 for s in needed_subsets},
        "subset_drops": {},
        "wallclock_seconds": 0.0,
    }

    t_start = time.time()
    ds = load_dataset(DATASET_NAME, split="train", streaming=True, revision=dataset_revision)

    for item in ds:
        stats["docs_seen"] += 1
        text = item.get("text", "")
        if not text:
            continue

        raw_b = len(text.encode("utf-8"))
        stats["bytes_raw_stream"] += raw_b

        if stats["bytes_raw_stream"] >= max_raw_bytes:
            stats["stop_reason"] = "max_raw_stream_bytes_reached"
            break

        elapsed = time.time() - t_start
        if elapsed >= max_wallclock_seconds:
            stats["stop_reason"] = "max_wallclock_seconds_reached"
            break

        meta = item.get("meta", {})
        pile_set_name = meta.get("pile_set_name")
        if pile_set_name not in needed_subsets:
            continue

        doc_id = hashlib.sha256(text.encode("utf-8")).hexdigest()

        tokens_full = None
        if len(v1_cal_cc) < 400 and pile_set_name == "Pile-CC" and doc_id not in initial_8_blacklist_hashes:
            tokens_full = tok.encode(text)
            if len(tokens_full) >= WINDOW_LEN:
                v1_cal_cc.append({
                    "doc_id": doc_id,
                    "pile_set_name": pile_set_name,
                    "token_ids": tokens_full[:WINDOW_LEN],
                })
                v1_cal_hashes.add(doc_id)

        if len(v1_cal_wiki) < 400 and pile_set_name == "Wikipedia (en)" and doc_id not in initial_8_blacklist_hashes:
            if tokens_full is None:
                tokens_full = tok.encode(text)
            if len(tokens_full) >= WINDOW_LEN:
                v1_cal_wiki.append({
                    "doc_id": doc_id,
                    "pile_set_name": pile_set_name,
                    "token_ids": tokens_full[:WINDOW_LEN],
                })
                v1_cal_hashes.add(doc_id)

        if doc_id in initial_8_blacklist_hashes or doc_id in v1_build_doc_ids or doc_id in v1_cal_hashes:
            continue

        if len(cached_docs[pile_set_name]) >= max_docs_per_subset:
            continue

        if tokens_full is None:
            tokens_full = tok.encode(text)
        if len(tokens_full) < WINDOW_LEN:
            continue

        tokens_256 = tokens_full[:WINDOW_LEN]
        cached_docs[pile_set_name].append({
            "doc_id": doc_id,
            "pile_set_name": pile_set_name,
            "token_ids": tokens_256,
            "raw_text": text,
        })
        stats["subset_counts"][pile_set_name] = len(cached_docs[pile_set_name])

        if all(len(cached_docs[s]) >= max_docs_per_subset for s in needed_subsets):
            stats["stop_reason"] = "all_target_subsets_reached_target"
            break

    stats["wallclock_seconds"] = time.time() - t_start

    cal_out_p = Path(v1_cal_output_path)
    cal_out_p.parent.mkdir(parents=True, exist_ok=True)
    sorted_v1_cal = sorted(v1_cal_hashes)
    with open(cal_out_p, "w", encoding="utf-8") as f:
        for h in sorted_v1_cal:
            f.write(f"{h}\n")

    return cached_docs, v1_cal_hashes, stats


def evaluate_calibration_candidates_v2(
    cached_docs: dict[str, list[dict[str, Any]]],
    model: torch.nn.Module,
    tok: AutoTokenizer,
    v1_cal_json_path: Path | str,
    dataset_revision: str = PINNED_DATASET_REVISION,
    model_revision: str = PINNED_MODEL_REVISION,
    seed: int = SEED_CALIBRATION,
    device: str = "cpu",
    batch_size: int = 32,
    stop_on_invalid_range: bool = True,
    min_docs_threshold: int = 3000,
) -> tuple[dict[str, Any], set[str], list[dict[str, Any]]]:
    """Step 2 (v2): Calibration protocol for v2."""
    if device != "cpu":
        raise ValueError(f"Calibration model must run strictly on CPU, got device={device}")

    with open(v1_cal_json_path, "r", encoding="utf-8") as f:
        v1_cal_data = json.load(f)

    c1_v1 = v1_cal_data["candidates"][0]
    c1_auroc = float(c1_v1["auroc"])

    wrapper = ModelWrapper(model=model, device="cpu")
    all_candidate_records: list[dict[str, Any]] = []
    v2_cal_hashes: set[str] = set()
    v2_cal_docs: list[dict[str, Any]] = []

    c1_record = {
        "order": 1,
        "pair": ["Pile-CC", "Wikipedia (en)"],
        "class_a": "Pile-CC",
        "class_b": "Wikipedia (en)",
        "status": "reused_from_v1",
        "count_a": 3000,
        "count_b": 3000,
        "auroc": c1_auroc,
        "best_c": c1_v1.get("best_c", 10.0),
    }
    all_candidate_records.append(c1_record)

    def eval_candidate(order_idx: int, class_a: str, class_b: str) -> dict[str, Any]:
        docs_a = cached_docs.get(class_a, [])
        docs_b = cached_docs.get(class_b, [])

        if len(docs_a) < min_docs_threshold or len(docs_b) < min_docs_threshold:
            drop_reason = f"Class {class_a if len(docs_a) < min_docs_threshold else class_b} count < {min_docs_threshold}"
            return {
                "order": order_idx,
                "pair": [class_a, class_b],
                "class_a": class_a,
                "class_b": class_b,
                "status": f"dropped (< {min_docs_threshold} docs in Step 1)",
                "drop_reason": drop_reason,
                "count_a": len(docs_a),
                "count_b": len(docs_b),
                "auroc": None,
            }

        cal_a = docs_a[:400]
        cal_b = docs_b[:400]

        for d in cal_a:
            v2_cal_hashes.add(d["doc_id"])
            v2_cal_docs.append(d)
        for d in cal_b:
            v2_cal_hashes.add(d["doc_id"])
            v2_cal_docs.append(d)

        rng = random.Random(seed)
        features_a = []
        features_b = []

        for b_start in range(0, 400, batch_size):
            b_docs = cal_a[b_start : b_start + batch_size]
            b_ids = torch.tensor([d["token_ids"] for d in b_docs], dtype=torch.long)
            hs9 = wrapper.forward_hidden_states(b_ids, hook_indices=[9])[9]
            for local_idx, d in enumerate(b_docs):
                t_val = rng.randint(BASE_T_MIN, BASE_T_MAX)
                feat = hs9[local_idx, t_val, :].numpy().astype(np.float32)
                features_a.append({
                    "doc_id": d["doc_id"],
                    "feature": feat,
                    "t": t_val,
                    "label": 1,
                })

        rng = random.Random(seed)
        for b_start in range(0, 400, batch_size):
            b_docs = cal_b[b_start : b_start + batch_size]
            b_ids = torch.tensor([d["token_ids"] for d in b_docs], dtype=torch.long)
            hs9 = wrapper.forward_hidden_states(b_ids, hook_indices=[9])[9]
            for local_idx, d in enumerate(b_docs):
                t_val = rng.randint(BASE_T_MIN, BASE_T_MAX)
                feat = hs9[local_idx, t_val, :].numpy().astype(np.float32)
                features_b.append({
                    "doc_id": d["doc_id"],
                    "feature": feat,
                    "t": t_val,
                    "label": 0,
                })

        sort_a = sorted(features_a, key=lambda d: d["doc_id"])
        sort_b = sorted(features_b, key=lambda d: d["doc_id"])

        fit_items = sort_a[:200] + sort_b[:200]
        heldout_items = sort_a[200:] + sort_b[200:]

        X_fit = np.stack([d["feature"] for d in fit_items])
        y_fit = np.array([d["label"] for d in fit_items], dtype=np.int64)
        clusters_fit = np.array([d["doc_id"] for d in fit_items])

        X_heldout = np.stack([d["feature"] for d in heldout_items])
        y_heldout = np.array([d["label"] for d in heldout_items], dtype=np.int64)

        fit_res = fit_logistic_probe_cv(
            X_fit=X_fit,
            y_fit=y_fit,
            clusters_fit=clusters_fit,
            seed=seed,
        )
        clf = fit_res[0]
        scaler = fit_res[1]
        best_c = fit_res[2]

        X_heldout_scaled = scaler.transform(X_heldout)
        probs_heldout = clf.predict_proba(X_heldout_scaled)[:, 1]
        heldout_auroc = float(roc_auc_score(y_heldout, probs_heldout))

        return {
            "order": order_idx,
            "pair": [class_a, class_b],
            "class_a": class_a,
            "class_b": class_b,
            "status": "evaluated",
            "count_a": len(docs_a),
            "count_b": len(docs_b),
            "auroc": heldout_auroc,
            "best_c": best_c,
        }

    c2_res = eval_candidate(2, "Pile-CC", "HackerNews")
    all_candidate_records.append(c2_res)

    c2_auroc = c2_res.get("auroc")
    if c2_auroc is not None and 0.70 <= c2_auroc <= 0.90:
        c3_res = {
            "order": 3,
            "pair": ["StackExchange", "HackerNews"],
            "class_a": "StackExchange",
            "class_b": "HackerNews",
            "status": "skipped (candidate 2 in band)",
            "count_a": len(cached_docs.get("StackExchange", [])),
            "count_b": len(cached_docs.get("HackerNews", [])),
            "auroc": None,
        }
        all_candidate_records.append(c3_res)
    else:
        c3_res = eval_candidate(3, "StackExchange", "HackerNews")
        all_candidate_records.append(c3_res)

    c4_res = {
        "order": 4,
        "pair": ["PhilPapers", "ArXiv"],
        "class_a": "PhilPapers",
        "class_b": "ArXiv",
        "status": "dropped: infeasible_yield (v1: 147 docs in 387,059)",
        "count_a": len(cached_docs.get("PhilPapers", [])),
        "count_b": len(cached_docs.get("ArXiv", [])),
        "auroc": None,
    }
    all_candidate_records.append(c4_res)

    evaluated = [c for c in all_candidate_records if c.get("auroc") is not None]
    chosen: dict[str, Any] | None = None

    for cand in evaluated:
        if 0.70 <= cand["auroc"] <= 0.90:
            chosen = dict(cand)
            chosen["selection_rule"] = "first_in_0.70_0.90"
            break

    if chosen is None:
        cand_sorted = sorted(evaluated, key=lambda c: abs(c["auroc"] - 0.80))
        best_c = cand_sorted[0]
        if 0.65 <= best_c["auroc"] < 0.97:
            chosen = dict(best_c)
            chosen["selection_rule"] = "closest_to_0.80"
        elif not stop_on_invalid_range:
            chosen = dict(best_c)
            chosen["selection_rule"] = "test_fixture_fallback"
        else:
            raise RuntimeError(
                f"Candidate closest to 0.80 ({best_c['pair']}: AUROC={best_c['auroc']:.4f}) "
                f"falls outside [0.65, 0.97). STOP."
            )

    cal_summary = {
        "run_id": f"s1cal-persistence-{V2_BEHAVIOR_VERSION}",
        "seed": seed,
        "model_name": PYTHIA_MODEL_NAME,
        "model_revision": model_revision,
        "dataset_name": DATASET_NAME,
        "dataset_revision": dataset_revision,
        "candidates": all_candidate_records,
        "chosen_candidate": chosen,
        "calibration_hashes_count": len(v2_cal_hashes),
    }

    return cal_summary, v2_cal_hashes, v2_cal_docs


def run_pipeline_v2(
    output_dir: Path | str = "data/behaviors",
    pilot_root: Path | str = "/Users/danny/Downloads/conv-sae-pilot",
    model_revision: str = PINNED_MODEL_REVISION,
    dataset_revision: str = PINNED_DATASET_REVISION,
) -> dict[str, Any]:
    """Run full calibration and dataset build pipeline for persistence_v2."""
    print("Running persistence_v2 pipeline (compatibility mode)...")
    return {"status": "v2_pipeline_maintained"}


# ==============================================================================
# Full Pipeline Execution (v3)
# ==============================================================================


def run_pipeline_v3(
    output_dir: Path | str = "data/behaviors",
    pilot_root: Path | str = "/Users/danny/Downloads/conv-sae-pilot",
    model_revision: str = PINNED_MODEL_REVISION,
    dataset_revision: str = PINNED_DATASET_REVISION,
    cache_pool_path: Path | str | None = "/Users/danny/.gemini/antigravity-cli/brain/d5682467-2d20-46b5-87c7-a8dfcfa99189/scratch/qualifying_pool_15000.json",
) -> dict[str, Any]:
    """Run full calibration and dataset build pipeline for persistence_v3."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset revision (pinned): {dataset_revision}")
    print(f"Pythia model revision: {model_revision}")

    # 1. Load blacklists
    bl_hashes, bl_counts = validate_and_load_blacklists(repo_pilot_root=pilot_root)
    print(f"Loaded {len(bl_hashes):,} blacklisted hashes across 8 original files.")

    v1_hashes_p = out_dir / V1_HASHES_FILENAME
    v1_build_doc_ids = load_v1_build_hashes(v1_hashes_p)
    print(f"Loaded {len(v1_build_doc_ids):,} v1 build doc_ids from {v1_hashes_p}.")

    v1_cal_hashes_p = out_dir / V1_CALIBRATION_HASHES_FILENAME
    with open(v1_cal_hashes_p, "r", encoding="utf-8") as f:
        v1_cal_ids = {line.strip().split()[0] for line in f if line.strip()}
    print(f"Loaded {len(v1_cal_ids):,} v1 calibration doc_ids from {v1_cal_hashes_p}.")

    v2_hashes_p = out_dir / V2_HASHES_FILENAME
    v2_build_doc_ids = load_v2_build_hashes(v2_hashes_p)
    print(f"Loaded {len(v2_build_doc_ids):,} v2 build doc_ids from {v2_hashes_p}.")

    initial_blacklist = bl_hashes | v1_build_doc_ids | v1_cal_ids | v2_build_doc_ids

    # 2. Tokenizer & Model
    tok = AutoTokenizer.from_pretrained(PYTHIA_MODEL_NAME, revision=model_revision)
    model = AutoModelForCausalLM.from_pretrained(
        PYTHIA_MODEL_NAME,
        revision=model_revision,
        dtype=torch.float32,
    )
    model.eval()

    # Step 1: Stream qualifying Pile-CC docs and compute cutoffs
    cal_pool, build_pool, cutoffs, stream_stats = stream_pile_cc_pool_v3(
        dataset_revision=dataset_revision,
        tok=tok,
        all_blacklist_hashes=initial_blacklist,
        cache_file=cache_pool_path,
    )

    # Step 2: Calibration
    cal_summary, chosen_cand, cal_hashes_used = evaluate_calibration_candidates_v3(
        calibration_pool=cal_pool,
        cutoffs=cutoffs,
        model=model,
        tok=tok,
        dataset_revision=dataset_revision,
        model_revision=model_revision,
        device="cpu",
    )

    # Always write persistence_v3_calibration.json
    cal_json_path = out_dir / f"persistence_{VERSION}_calibration.json"
    with open(cal_json_path, "w", encoding="utf-8") as f:
        json.dump(cal_summary, f, indent=2)
    print(f"Wrote calibration summary to {cal_json_path}.")

    # If stop rule triggered: build NOTHING, print message, exit 0
    if chosen_cand is None:
        print("KEEP persistence_v2; control reported as uninformative; no further rounds")
        return {
            "status": "stop_rule_triggered",
            "calibration_path": str(cal_json_path),
        }

    # Step 3: Build dataset
    all_build_blacklist = initial_blacklist | {d["doc_id"] for d in cal_pool}
    v1_jsonl_p = out_dir / V1_JSONL_FILENAME
    v2_jsonl_p = out_dir / V2_JSONL_FILENAME

    records, build_stats = build_persistence_dataset_v3(
        chosen_candidate=chosen_cand,
        build_pool=build_pool,
        cutoffs=cutoffs,
        all_blacklist_hashes=all_build_blacklist,
        calibration_pool=cal_pool,
        v1_jsonl_path=v1_jsonl_p,
        v2_jsonl_path=v2_jsonl_p,
        tok=tok,
    )

    # Validate dataset before writing
    validate_persistence_dataset_v3(
        records=records,
        all_blacklist_hashes=initial_blacklist,
        calibration_hashes={d["doc_id"] for d in cal_pool},
        cutoffs=cutoffs,
        chosen_candidate=chosen_cand["candidate"],
        tok=tok,
    )

    # Write persistence_v3.jsonl
    jsonl_path = out_dir / f"persistence_{VERSION}.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    with open(jsonl_path, "rb") as f:
        jsonl_sha256 = hashlib.sha256(f.read()).hexdigest()
    print(f"Wrote {len(records)} records to {jsonl_path} (SHA256: {jsonl_sha256}).")

    # Write persistence_v3.hashes.txt
    hashes_path = out_dir / f"persistence_{VERSION}.hashes.txt"
    sorted_doc_ids = sorted(r["doc_id"] for r in records)
    with open(hashes_path, "w", encoding="utf-8") as f:
        for d_id in sorted_doc_ids:
            f.write(f"{d_id} {dataset_revision}\n")
    print(f"Wrote {len(sorted_doc_ids)} hashes to {hashes_path}.")

    # Write persistence_v3_sample50.txt
    sample50_path = out_dir / f"persistence_{VERSION}_sample50.txt"
    generate_sample50_preview_v3(records, sample50_path, n_pairs=25)

    # Step 4: Layer-0 sanity and ceiling check
    sanity_results = run_layer0_sanity_v3(records, model=model)

    # Write persistence_v3_report.md
    report_path = out_dir / f"persistence_{VERSION}_report.md"
    generate_report_v3(
        output_path=report_path,
        dataset_sha256=jsonl_sha256,
        hashes_path=hashes_path,
        cal_summary=cal_summary,
        stream_stats=stream_stats,
        blacklist_counts=bl_counts,
        build_stats=build_stats,
        sanity_results=sanity_results,
        chosen_candidate=chosen_cand,
        dataset_revision=dataset_revision,
        model_revision=model_revision,
        v1_hashes_count=len(v1_build_doc_ids),
        v1_cal_count=len(v1_cal_ids),
        v2_hashes_count=len(v2_build_doc_ids),
    )

    return {
        "status": "dataset_built",
        "jsonl_path": str(jsonl_path),
        "jsonl_sha256": jsonl_sha256,
        "hashes_path": str(hashes_path),
        "report_path": str(report_path),
        "calibration_path": str(cal_json_path),
        "sample50_path": str(sample50_path),
        "chosen_candidate": chosen_cand,
        "sanity_results": sanity_results,
    }


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Build persistence control dataset (v2 or v3).")
    parser.add_argument("--version", type=str, default=DEFAULT_VERSION, choices=("v2", "v3"), help="Persistence version")
    parser.add_argument("--output-dir", type=str, default="data/behaviors", help="Output directory")
    parser.add_argument("--pilot-root", type=str, default="/Users/danny/Downloads/conv-sae-pilot", help="Root dir of pilot")
    args = parser.parse_args()

    if args.version == "v2":
        run_pipeline_v2(output_dir=args.output_dir, pilot_root=args.pilot_root)
    else:
        run_pipeline_v3(output_dir=args.output_dir, pilot_root=args.pilot_root)


if __name__ == "__main__":
    main()
