"""Structural commitments: an opened quote, bracket, or announced list that is not yet closed (PLAN.md 3.1).

Ticket: #8. Stage 1 dataset builder for structural commitments (open bracket / open quote).
Constructs minimal pairs for "is a bracket or quote still open at position t"
using token substitution at identical positions on Pile-CC or Wikipedia (en) text.
Sub-behaviors: paren (" (" / ")") and curly_quote (" “" / "”").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

WINDOW_LEN = 256
DEFAULT_SEED = 20261106
SCAN_CAP_BYTES = 200_000_000          # 200 MB scanned non-blacklisted text
MAX_RAW_STREAM_BYTES = 2_000_000_000  # 2 GB raw stream safety cap
MAX_WALLCLOCK_SECONDS = 14_400        # 4 hours wall-clock safety cap
TARGET_PAIRS_PER_SUB = 1000
TARGET_PAIRS_TOTAL = 2000
VALID_SUBSETS = {"Pile-CC", "Wikipedia (en)"}

BASE_T_MIN = 84
BASE_T_MAX = 255
BASE_C_MIN_DIST = 8
BASE_C_MAX_DIST = 38
BASE_O_MIN_DIST = 2
BASE_O_MAX_DIST = 30


def is_contraction(token_str: str) -> bool:
    """True for standard contractions such as 's, 't, 're, 've, 'll, 'd, 'm."""
    s = token_str.strip()
    return (s.startswith("'") or s.startswith("’")) and len(s) > 1 and s[1:].isalpha()


def get_excluded_token_ids(tok: AutoTokenizer) -> set[int]:
    """Conservative bracket/quote filter:
    Excludes all tokens containing brackets ()[]{} or double quotes \"“”.
    Excludes standalone apostrophe / single-quote tokens (' ’ ‘).
    Allows contractions such as 's, 't, 're, etc.
    """
    excluded = set()
    for tid in range(tok.vocab_size):
        dec = tok.decode([tid])
        if any(c in dec for c in "()[]{}\"“”"):
            excluded.add(tid)
        elif "'" in dec or "‘" in dec or "’" in dec:
            if not is_contraction(dec):
                excluded.add(tid)
    return excluded


def is_plain_word(token_id: int, tok: AutoTokenizer) -> bool:
    """True if token is alphanumeric (not whitespace or punctuation)."""
    s = tok.decode([token_id]).strip()
    return bool(s and s.isalnum())


def verify_tokens(tok: AutoTokenizer) -> dict[str, tuple[int, int]]:
    """Verifies that exact opener and closer tokens are single Pythia token IDs.
    Returns mapping from sub-behavior name to (opener_token_id, closer_token_id).
    """
    paren_open_ids = tok.encode(" (")
    paren_close_ids = tok.encode(")")
    curly_open_ids = tok.encode(" “")
    curly_close_ids = tok.encode("”")

    errs = []
    if len(paren_open_ids) != 1:
        errs.append(f"paren opener ' (' is not single token id: {paren_open_ids}")
    if len(paren_close_ids) != 1:
        errs.append(f"paren closer ')' is not single token id: {paren_close_ids}")
    if len(curly_open_ids) != 1:
        errs.append(f"curly opener ' “' is not single token id: {curly_open_ids}")
    if len(curly_close_ids) != 1:
        errs.append(f"curly closer '”' is not single token id: {curly_close_ids}")

    if errs:
        raise ValueError("Token verification failed: " + "; ".join(errs))

    return {
        "paren": (paren_open_ids[0], paren_close_ids[0]),
        "curly_quote": (curly_open_ids[0], curly_close_ids[0]),
    }


def load_blacklists(paths: list[str]) -> set[str]:
    """Load union of blacklist document hashes from specified paths."""
    skip_hashes = set()
    for p in paths:
        if os.path.exists(p):
            with open(p) as f:
                for line in f:
                    h = line.strip()
                    if h:
                        skip_hashes.add(h)
    return skip_hashes


def find_structural_pair(
    tokens: list[int],
    tok: AutoTokenizer,
    rng: random.Random,
    excluded_tokens: set[int],
) -> dict[str, Any] | None:
    """Finds valid (t, c, o) for base difficulty on one document.
    Returns dict with indices or None if document cannot form a qualifying pair.
    """
    t = rng.randint(BASE_T_MIN, BASE_T_MAX)

    # Candidate document filter: in token positions 0..t, no bracket or quote token
    if any(tokens[p] in excluded_tokens for p in range(t + 1)):
        return None

    c_lo = t - BASE_C_MAX_DIST
    c_hi = t - BASE_C_MIN_DIST
    c_candidates = [c for c in range(c_lo, c_hi + 1) if is_plain_word(tokens[c], tok)]
    if not c_candidates:
        return None
    rng.shuffle(c_candidates)

    found_c = None
    found_o = None
    for c in c_candidates:
        o_lo = c - BASE_O_MAX_DIST
        o_hi = c - BASE_O_MIN_DIST
        o_candidates = [o for o in range(o_lo, o_hi + 1) if is_plain_word(tokens[o], tok)]
        if o_candidates:
            found_c = c
            found_o = rng.choice(o_candidates)
            break

    if found_c is None or found_o is None:
        return None

    c, o = found_c, found_o

    # Distance rule & non-negative assertions
    assert 16 <= o < c <= t - 8, f"Invalid indices: o={o}, c={c}, t={t}"
    assert 2 <= c - o <= 30, f"c-o distance out of range: {c - o}"
    assert 8 <= t - c <= 38, f"t-c distance out of range: {t - c}"

    return {
        "t": t,
        "c": c,
        "o": o,
        "orig_o_token": tokens[o],
        "orig_c_token": tokens[c],
    }


def run_construction_checks(
    records: list[dict[str, Any]],
    stats: dict[str, Any],
    tok: AutoTokenizer,
    skip_hashes: set[str],
) -> str:
    """Verifies all construction invariants on 100% of pairs before any probe is run.
    Formats 10 example pairs as token strings with changed tokens marked.
    """
    lines = []
    lines.append("=" * 80)
    lines.append("CONSTRUCTION CHECK REPORT (100% verification before sanity probe)")
    lines.append("-" * 80)
    lines.append("Stream filter counts:")
    for k, v in stats.items():
        lines.append(f"  {k}: {v}")
    lines.append("-" * 80)

    # Group by pair_id
    pairs_by_id: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        pairs_by_id[r["pair_id"]].append(r)

    total_pairs = len(pairs_by_id)
    lines.append(f"Total pairs to verify: {total_pairs} ({len(records)} records)")
    assert total_pairs == TARGET_PAIRS_TOTAL, f"Expected {TARGET_PAIRS_TOTAL} pairs, got {total_pairs}"
    assert len(records) == 2 * TARGET_PAIRS_TOTAL, f"Expected {2 * TARGET_PAIRS_TOTAL} records, got {len(records)}"

    # Blacklist & split uniqueness checks
    doc_to_split: dict[str, str] = {}
    sub_split_counts: dict[str, Counter[str]] = {
        "paren": Counter(),
        "curly_quote": Counter(),
    }
    sub_label_counts: dict[str, Counter[bool]] = {
        "paren": Counter(),
        "curly_quote": Counter(),
    }

    sample_pairs_printed = 0

    for pid in sorted(pairs_by_id):
        pair_exs = pairs_by_id[pid]
        assert len(pair_exs) == 2, f"Pair {pid} does not have exactly 2 records"
        ex_pos = pair_exs[0] if pair_exs[0]["label"] else pair_exs[1]
        ex_neg = pair_exs[1] if pair_exs[0]["label"] else pair_exs[0]

        assert ex_pos["label"] is True and ex_neg["label"] is False
        assert ex_pos["t"] == ex_neg["t"]
        assert ex_pos["o"] == ex_neg["o"]
        assert ex_pos["c"] == ex_neg["c"]
        assert ex_pos["doc_id"] == ex_neg["doc_id"]
        assert ex_pos["split"] == ex_neg["split"]
        assert ex_pos["sub_behavior"] == ex_neg["sub_behavior"]
        assert ex_pos["opener_token_id"] == ex_neg["opener_token_id"]
        assert ex_pos["closer_token_id"] == ex_neg["closer_token_id"]

        doc_h = ex_pos["doc_id"]
        assert doc_h not in skip_hashes, f"Pair {pid} doc_id {doc_h} is in blacklist!"
        if doc_h in doc_to_split:
            assert doc_to_split[doc_h] == ex_pos["split"], f"Doc {doc_h} in multiple splits!"
        doc_to_split[doc_h] = ex_pos["split"]

        sub = ex_pos["sub_behavior"]
        sp = ex_pos["split"]
        sub_split_counts[sub][sp] += 1
        sub_label_counts[sub][ex_pos["label"]] += 1
        sub_label_counts[sub][ex_neg["label"]] += 1

        t = ex_pos["t"]
        o = ex_pos["o"]
        c = ex_pos["c"]
        p_tok = ex_pos["token_ids"]
        n_tok = ex_neg["token_ids"]

        assert len(p_tok) == WINDOW_LEN and len(n_tok) == WINDOW_LEN

        # 1. Tokens differ ONLY at c
        for idx in range(WINDOW_LEN):
            if idx == c:
                assert p_tok[c] != n_tok[c], f"Pair {pid}: tokens at c must differ"
            else:
                assert p_tok[idx] == n_tok[idx], f"Pair {pid}: tokens differ at {idx} but c={c}"

        # 2. Window ending at t is identical
        assert p_tok[t - 3 : t + 1] == n_tok[t - 3 : t + 1], f"Pair {pid}: 4-token window at t differs"

        # 3. Distance rules and index bounds
        assert 16 <= o < c <= t - 8, f"Pair {pid}: indices out of bounds: 16 <= {o} < {c} <= {t - 8}"
        assert o >= 0 and c >= 0 and t >= 0 and t < WINDOW_LEN, f"Pair {pid}: negative/overflow index"
        assert 2 <= c - o <= 30, f"Pair {pid}: c-o={c-o} not in [2, 30]"
        assert 8 <= t - c <= 38, f"Pair {pid}: t-c={t-c} not in [8, 38]"

        # 4. Opener and closer token IDs
        op_id = ex_pos["opener_token_id"]
        cl_id = ex_pos["closer_token_id"]
        assert p_tok[o] == op_id and n_tok[o] == op_id, f"Pair {pid}: opener mismatch at o"
        assert n_tok[c] == cl_id, f"Pair {pid}: closer mismatch at c in negative"

        if sample_pairs_printed < 10:
            sample_pairs_printed += 1
            lines.append(f"\n--- Example Pair {sample_pairs_printed} (pair_id={pid}, sub={sub}, split={sp}) ---")
            lines.append(f"Positions: t={t}, c={c}, o={o} | distances: t-c={t - c}, c-o={c - o}")
            lines.append(f"Tokens: opener={tok.decode([op_id])!r} | orig_c={tok.decode([p_tok[c]])!r} | closer={tok.decode([cl_id])!r}")
            win_toks = [tok.decode([x]) for x in p_tok[t - 3 : t + 1]]
            lines.append(f"Window at t (identical across pair): {win_toks}")

            snip_lo = max(0, o - 3)
            snip_hi = min(WINDOW_LEN, t + 4)
            pos_parts, neg_parts = [], []
            for idx in range(snip_lo, snip_hi):
                dec_p = tok.decode([p_tok[idx]])
                dec_n = tok.decode([n_tok[idx]])
                if idx == o:
                    pos_parts.append(f"[OPENER: {dec_p}]")
                    neg_parts.append(f"[OPENER: {dec_n}]")
                elif idx == c:
                    pos_parts.append(f"[ORIG_C: {dec_p}]")
                    neg_parts.append(f"[CLOSER: {dec_n}]")
                elif idx == t:
                    pos_parts.append(f"[T: {dec_p}]")
                    neg_parts.append(f"[T: {dec_n}]")
                else:
                    pos_parts.append(dec_p)
                    neg_parts.append(dec_n)
            lines.append("Pos (open):   " + "".join(pos_parts).replace("\n", " "))
            lines.append("Neg (closed): " + "".join(neg_parts).replace("\n", " "))

    # Verify balance
    for sub in ("paren", "curly_quote"):
        assert sub_split_counts[sub]["fit"] == 500, f"{sub} fit count: {sub_split_counts[sub]['fit']}"
        assert sub_split_counts[sub]["select"] == 250, f"{sub} select count: {sub_split_counts[sub]['select']}"
        assert sub_split_counts[sub]["test"] == 250, f"{sub} test count: {sub_split_counts[sub]['test']}"
        assert sub_label_counts[sub][True] == 1000, f"{sub} positive count: {sub_label_counts[sub][True]}"
        assert sub_label_counts[sub][False] == 1000, f"{sub} negative count: {sub_label_counts[sub][False]}"

    lines.append("\n" + "=" * 80)
    lines.append(f"ALL {total_pairs} PAIRS PASSED 100% OF CONSTRUCTION ASSERTIONS.")
    lines.append("=" * 80)
    return "\n".join(lines)


def build_dataset(
    tok: AutoTokenizer | None = None,
    seed: int = DEFAULT_SEED,
    target_pairs_per_sub: int = TARGET_PAIRS_PER_SUB,
    max_scan_bytes: int = SCAN_CAP_BYTES,
    output_dir: str = "data/behaviors",
    blacklist_paths: list[str] | None = None,
    doc_iter: Iterator[dict] | None = None,
) -> dict[str, Any]:
    """Build the real structural_v1 dataset for ticket #8 (structural commitments).
    Emits data/behaviors/structural_v1.jsonl and data/behaviors/structural_v1.hashes.txt.
    """
    if tok is None:
        tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")

    token_pairs = verify_tokens(tok)
    excluded_tokens = get_excluded_token_ids(tok)

    if blacklist_paths is None:
        blacklist_paths = [
            "/Users/danny/Downloads/conv-sae-pilot/pilot_stage1/blacklist_hashes.txt",
            "data/behaviors/multitoken_entity_v2.hashes.txt",
            "data/behaviors/multitoken_entity.v1.hashes.txt",
        ]
    skip_hashes = load_blacklists(blacklist_paths)
    print(f"[Structural v1] Loaded {len(skip_hashes)} blacklisted hashes to skip.")

    os.makedirs(output_dir, exist_ok=True)
    jsonl_path = os.path.join(output_dir, "structural_v1.jsonl")
    hashes_path = os.path.join(output_dir, "structural_v1.hashes.txt")

    if doc_iter is None:
        print("[Structural v1] Streaming from monology/pile-uncopyrighted...")
        doc_iter = iter(load_dataset("monology/pile-uncopyrighted", split="train", streaming=True))

    stats: dict[str, Any] = {
        "seed": seed,
        "docs_seen": 0,
        "docs_skipped_subset": 0,
        "docs_skipped_blacklist": 0,
        "docs_scanned": 0,
        "bytes_scanned_exact": 0,
        "bytes_raw_stream": 0,
        "max_scan_bytes": max_scan_bytes,
        "empty_text": 0,
        "too_short_lt_256": 0,
        "no_qualifying_pair": 0,
        "qualifying": 0,
        "paren_count": 0,
        "curly_quote_count": 0,
        "stop_reason": "stream_exhausted",
    }

    paren_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    curly_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    t_start = time.time()
    global_pair_id = 0

    for item in doc_iter:
        stats["docs_seen"] += 1
        meta = item.get("meta", {})
        text = item.get("text", "")
        if not text:
            stats["empty_text"] += 1
            continue

        raw_b = len(text.encode("utf-8"))
        stats["bytes_raw_stream"] += raw_b

        # Safety caps
        if stats["bytes_raw_stream"] >= MAX_RAW_STREAM_BYTES or (time.time() - t_start) >= MAX_WALLCLOCK_SECONDS:
            print("[Structural v1] Safety cap reached during streaming.")
            stats["stop_reason"] = "safety_cap"
            break

        if meta.get("pile_set_name") not in VALID_SUBSETS:
            stats["docs_skipped_subset"] += 1
            continue

        doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if doc_hash in skip_hashes:
            stats["docs_skipped_blacklist"] += 1
            continue

        stats["bytes_scanned_exact"] += raw_b
        stats["docs_scanned"] += 1

        if stats["bytes_scanned_exact"] >= max_scan_bytes and stats["qualifying"] > 0:
            print(f"[Structural v1] 200 MB scanned non-blacklisted cap reached ({stats['bytes_scanned_exact']:,} bytes).")
            stats["stop_reason"] = "scan_budget"
            break

        tokens_full = tok.encode(text)
        if len(tokens_full) < WINDOW_LEN:
            stats["too_short_lt_256"] += 1
            continue

        tokens = tokens_full[:WINDOW_LEN]
        rng = random.Random(f"{seed}:{doc_hash}")

        pair_info = find_structural_pair(tokens, tok, rng, excluded_tokens)
        if pair_info is None:
            stats["no_qualifying_pair"] += 1
            continue

        need_paren = len(paren_pairs) < target_pairs_per_sub
        need_curly = len(curly_pairs) < target_pairs_per_sub

        if not need_paren and not need_curly:
            stats["stop_reason"] = "target_reached"
            break

        if need_paren and need_curly:
            sub = "paren" if (len(paren_pairs) <= len(curly_pairs)) else "curly_quote"
        elif need_paren:
            sub = "paren"
        else:
            sub = "curly_quote"

        op_id, cl_id = token_pairs[sub]
        t = pair_info["t"]
        c = pair_info["c"]
        o = pair_info["o"]

        pos_tokens = list(tokens)
        pos_tokens[o] = op_id
        # pos_tokens[c] stays as original word

        neg_tokens = list(tokens)
        neg_tokens[o] = op_id
        neg_tokens[c] = cl_id

        global_pair_id += 1
        stats["qualifying"] += 1
        if sub == "paren":
            stats["paren_count"] += 1
        else:
            stats["curly_quote_count"] += 1

        pos_rec = {
            "text": tok.decode(pos_tokens),
            "token_ids": pos_tokens,
            "span": [t, t + 1],
            "label": True,  # Label 1 = still open at t
            "behavior": "structural",
            "doc_id": doc_hash,
            "pair_id": global_pair_id,
            "split": "unassigned",
            "sub_behavior": sub,
            "o": o,
            "c": c,
            "t": t,
            "opener_token_id": op_id,
            "closer_token_id": cl_id,
            "target_token_ids": pos_tokens[t - 3 : t + 1],
        }

        neg_rec = {
            "text": tok.decode(neg_tokens),
            "token_ids": neg_tokens,
            "span": [t, t + 1],
            "label": False,  # Label 0 = closed at t
            "behavior": "structural",
            "doc_id": doc_hash,
            "pair_id": global_pair_id,
            "split": "unassigned",
            "sub_behavior": sub,
            "o": o,
            "c": c,
            "t": t,
            "opener_token_id": op_id,
            "closer_token_id": cl_id,
            "target_token_ids": neg_tokens[t - 3 : t + 1],
        }

        if sub == "paren":
            paren_pairs.append((doc_hash, pos_rec, neg_rec))
        else:
            curly_pairs.append((doc_hash, pos_rec, neg_rec))

        if len(paren_pairs) >= target_pairs_per_sub and len(curly_pairs) >= target_pairs_per_sub:
            stats["stop_reason"] = "target_reached"
            break

    # Split 50/25/25 by document hash within each sub-behavior
    paren_pairs.sort(key=lambda x: x[0])
    curly_pairs.sort(key=lambda x: x[0])

    p_n = len(paren_pairs)
    p_fit = p_n // 2
    p_sel = p_n // 4
    paren_split = {
        "fit": paren_pairs[:p_fit],
        "select": paren_pairs[p_fit : p_fit + p_sel],
        "test": paren_pairs[p_fit + p_sel :],
    }

    c_n = len(curly_pairs)
    c_fit = c_n // 2
    c_sel = c_n // 4
    curly_split = {
        "fit": curly_pairs[:c_fit],
        "select": curly_pairs[c_fit : c_fit + c_sel],
        "test": curly_pairs[c_fit + c_sel :],
    }

    fit_pairs = paren_split["fit"] + curly_split["fit"]
    select_pairs = paren_split["select"] + curly_split["select"]
    test_pairs = paren_split["test"] + curly_split["test"]

    # Re-sort each combined split by doc_hash for determinism
    fit_pairs.sort(key=lambda x: x[0])
    select_pairs.sort(key=lambda x: x[0])
    test_pairs.sort(key=lambda x: x[0])

    for _, p_r, n_r in fit_pairs:
        p_r["split"] = "fit"
        n_r["split"] = "fit"
    for _, p_r, n_r in select_pairs:
        p_r["split"] = "select"
        n_r["split"] = "select"
    for _, p_r, n_r in test_pairs:
        p_r["split"] = "test"
        n_r["split"] = "test"

    all_records: list[dict[str, Any]] = []
    for _, p_r, n_r in fit_pairs + select_pairs + test_pairs:
        all_records.extend([p_r, n_r])

    # Re-index pair_ids deterministically 1..2000
    for idx in range(0, len(all_records), 2):
        pid = (idx // 2) + 1
        all_records[idx]["pair_id"] = pid
        all_records[idx + 1]["pair_id"] = pid

    # Run construction checks (100% pass required)
    check_report = run_construction_checks(all_records, stats, tok, skip_hashes)
    print(check_report, flush=True)

    # Write structural_v1.jsonl
    with open(jsonl_path, "w") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    with open(jsonl_path, "rb") as f:
        jsonl_sha256 = hashlib.sha256(f.read()).hexdigest()

    # Write structural_v1.hashes.txt
    used_hashes = sorted(set(r["doc_id"] for r in all_records))
    with open(hashes_path, "w") as f:
        for h in used_hashes:
            f.write(h + "\n")

    print(f"[Structural v1] Wrote {len(all_records)} records to {jsonl_path} (SHA256: {jsonl_sha256}).")
    print(f"[Structural v1] Wrote {len(used_hashes)} hashes to {hashes_path}.")

    return {
        "jsonl_path": jsonl_path,
        "hashes_path": hashes_path,
        "jsonl_sha256": jsonl_sha256,
        "total_records": len(all_records),
        "total_pairs": len(all_records) // 2,
        "stats": stats,
        "used_hashes_count": len(used_hashes),
        "check_report": check_report,
    }


def synthetic_split(split_name: str, jsonl_path: str = "data/behaviors/structural_v1.jsonl") -> list[dict[str, Any]]:
    """Return records for a given split ('fit', 'select', 'test') from the synthetic structural dataset."""
    records = []
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"{jsonl_path} does not exist. Run build_dataset first.")
    with open(jsonl_path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("split") == split_name:
                    records.append(r)
    return records


def mined_split(*args: Any, **kwargs: Any) -> Any:
    """Mined split is not implemented for structural commitments (#8 is synthetic minimal pairs)."""
    raise NotImplementedError("mined_split is not implemented for structural commitments (#8 is synthetic minimal pairs)")


def run_sanity_probes(
    jsonl_path: str = "data/behaviors/structural_v1.jsonl",
    pythia_model_name: str = "EleutherAI/pythia-160m",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute Sanity Check for structural commitments:
    (1) Position-only probe (log t) on fit, scored on select+test pooled. (Must be ~0.5000)
    (2) Layer-0 window probe (4 tokens ending at t), with 5-fold grouped CV on fit (group = doc_id),
        scored on select+test pooled. (Must be ~0.5000)
    Both are 0.5000 by construction because within every pair, positions and tokens at t are identical.
    """
    records: list[dict[str, Any]] = []
    with open(jsonl_path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    rec_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        rec_by_split[r["split"]].append(r)

    print(f"[Sanity] Split counts: fit={len(rec_by_split['fit'])}, "
          f"select={len(rec_by_split['select'])}, test={len(rec_by_split['test'])}")

    print(f"[Sanity] Loading Pythia-160m embedding weights from {pythia_model_name}...")
    model = AutoModelForCausalLM.from_pretrained(pythia_model_name)
    embed_weights = model.gpt_neox.embed_in.weight.detach().cpu().numpy()  # (50304, 768)

    def extract_features(split_records: list[dict[str, Any]]) -> dict[str, Any]:
        y = np.array([1 if r["label"] else 0 for r in split_records], dtype=int)
        groups = [r["doc_id"] for r in split_records]
        log_t = np.array([[np.log(float(r["t"]))] for r in split_records], dtype=np.float32)

        N = len(split_records)
        l0_win = np.zeros((N, 4 * 768), dtype=np.float32)
        for i, r in enumerate(split_records):
            tok_ids_win = r["target_token_ids"]
            l0_win[i] = embed_weights[tok_ids_win].reshape(-1)

        return {
            "y": y,
            "groups": groups,
            "log_t": log_t,
            "l0_win": l0_win,
        }

    f_fit = extract_features(rec_by_split["fit"])
    f_sel = extract_features(rec_by_split["select"])
    f_test = extract_features(rec_by_split["test"])

    # 1. Position-only probe
    sc_pos = StandardScaler()
    X_pos_fit = sc_pos.fit_transform(f_fit["log_t"])
    X_pos_sel = sc_pos.transform(f_sel["log_t"])
    X_pos_test = sc_pos.transform(f_test["log_t"])

    clf_pos = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=seed)
    clf_pos.fit(X_pos_fit, f_fit["y"])
    pos_probs_sel = clf_pos.predict_proba(X_pos_sel)[:, 1]
    pos_probs_test = clf_pos.predict_proba(X_pos_test)[:, 1]

    y_pooled = np.concatenate([f_sel["y"], f_test["y"]])
    pos_probs_pooled = np.concatenate([pos_probs_sel, pos_probs_test])
    pos_auc_pooled = float(roc_auc_score(y_pooled, pos_probs_pooled))

    # 2. Layer-0 window probe (5-fold grouped CV on fit with group = doc_id)
    c_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    groups_fit = f_fit["groups"]
    unique_groups = sorted(set(groups_fit))
    group_rank = {p: i for i, p in enumerate(unique_groups)}
    folds = np.array([group_rank[p] % 5 for p in groups_fit], dtype=int)

    best_c = c_grid[0]
    best_mean_cv = -1.0
    cv_scores = {}

    for c in sorted(c_grid):
        fold_aucs = []
        for k in range(5):
            tr, va = (folds != k), (folds == k)
            sc_k = StandardScaler()
            X_tr = sc_k.fit_transform(f_fit["l0_win"][tr])
            X_va = sc_k.transform(f_fit["l0_win"][va])
            clf_k = LogisticRegression(C=c, solver="lbfgs", max_iter=1000, random_state=seed)
            clf_k.fit(X_tr, f_fit["y"][tr])
            va_probs = clf_k.predict_proba(X_va)[:, 1]
            fold_aucs.append(roc_auc_score(f_fit["y"][va], va_probs))
        mean_cv = float(np.mean(fold_aucs))
        cv_scores[c] = mean_cv
        # Ascending C, strict >: ties keep smaller C
        if mean_cv > best_mean_cv:
            best_mean_cv = mean_cv
            best_c = c

    # Refit on all of fit with best C
    sc_win = StandardScaler()
    X_win_fit = sc_win.fit_transform(f_fit["l0_win"])
    X_win_sel = sc_win.transform(f_sel["l0_win"])
    X_win_test = sc_win.transform(f_test["l0_win"])

    clf_win = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000, random_state=seed)
    clf_win.fit(X_win_fit, f_fit["y"])

    probs_win_sel = clf_win.predict_proba(X_win_sel)[:, 1]
    probs_win_test = clf_win.predict_proba(X_win_test)[:, 1]
    probs_win_pooled = np.concatenate([probs_win_sel, probs_win_test])
    l0_win_auc_pooled = float(roc_auc_score(y_pooled, probs_win_pooled))

    print("\n=== SANITY PROBE RESULTS (structural_v1) ===")
    print(f"Position-only AUROC (pooled select+test): {pos_auc_pooled:.4f}")
    print(f"Layer-0 window AUROC (pooled select+test): {l0_win_auc_pooled:.4f}")
    print(f"  (Best C chosen: {best_c:g}, Mean fold CV AUROC on fit: {best_mean_cv:.4f})")

    # Gate check: [0.4950, 0.5050]
    pos_pass = 0.4950 <= pos_auc_pooled <= 0.5050
    l0_pass = 0.4950 <= l0_win_auc_pooled <= 0.5050

    if not pos_pass:
        print(f"[CONSTRUCTION BUG] Position-only AUROC {pos_auc_pooled:.4f} outside [0.4950, 0.5050]!")
    else:
        print(f"[GATE PASS] Position-only AUROC {pos_auc_pooled:.4f} within [0.4950, 0.5050].")

    if not l0_pass:
        print(f"[CONSTRUCTION BUG] Layer-0 window AUROC {l0_win_auc_pooled:.4f} outside [0.4950, 0.5050]!")
    else:
        print(f"[GATE PASS] Layer-0 window AUROC {l0_win_auc_pooled:.4f} within [0.4950, 0.5050].")

    return {
        "position_only_auc_pooled": pos_auc_pooled,
        "layer0_window_auc_pooled": l0_win_auc_pooled,
        "best_c": best_c,
        "cv_scores": cv_scores,
        "best_mean_cv": best_mean_cv,
        "pos_pass": pos_pass,
        "l0_pass": l0_pass,
    }


def main():
    parser = argparse.ArgumentParser(description="Build structural commitments dataset for ticket #8")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--target-pairs-per-sub", type=int, default=TARGET_PAIRS_PER_SUB)
    parser.add_argument("--max-scan-bytes", type=int, default=SCAN_CAP_BYTES)
    parser.add_argument("--output-dir", type=str, default="data/behaviors")
    parser.add_argument("--sanity-only", action="store_true", help="Run sanity probes only on existing jsonl")
    args = parser.parse_args()

    jsonl_path = os.path.join(args.output_dir, "structural_v1.jsonl")

    if args.sanity_only:
        sanity = run_sanity_probes(jsonl_path, seed=args.seed)
        return

    # Build dataset
    res = build_dataset(
        seed=args.seed,
        target_pairs_per_sub=args.target_pairs_per_sub,
        max_scan_bytes=args.max_scan_bytes,
        output_dir=args.output_dir,
    )

    # Freeze: compute SHA256 before sanity probes
    with open(res["jsonl_path"], "rb") as f:
        pre_sha256 = hashlib.sha256(f.read()).hexdigest()

    # Run sanity probes
    sanity = run_sanity_probes(res["jsonl_path"], seed=args.seed)

    # Freeze: compute SHA256 after sanity probes (must be identical)
    with open(res["jsonl_path"], "rb") as f:
        post_sha256 = hashlib.sha256(f.read()).hexdigest()
    assert pre_sha256 == post_sha256, "CRITICAL: SHA256 changed after sanity evaluation!"

    print(f"\n[Structural v1] Final frozen SHA256: {post_sha256}")


if __name__ == "__main__":
    main()
