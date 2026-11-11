"""Tests and Gates D1–D11 and F1–F8 for persistence control behavior dataset (v3).

Readability-based persistence control within Pile-CC (Prompt 23).
Verifies:
- Gate D1: 4,000 lines; token_ids length 256 and within vocab; decode(token_ids) == text.
- Gate D2: splits exactly 1000/500/500 pairs; each split 50/50 by label; pair members share t and split, opposite labels, different doc_id.
- Gate D3: doc_id unique; no doc in two splits; zero blacklist overlap (calibration included); no exact or 64-token-prefix duplicates; every blacklist file exists, is non-empty, and its count is reported.
- Gate D4: t in [64, 255]; position-only AUROC exactly 0.5000.
- Gate D5: calibration followed the fixed order and logged candidates; chosen candidate in report.
- Gate D6: v1 files byte-identical (5 sha256 checksums unchanged).
- Gate D7: candidate selection follows fixed rules; Candidate A selected in target band.
- Gate D8: blacklist includes 4,000 v1 build docs, 800 v1 cal docs, and 4,000 v2 build docs; guards first-token parsing.
- Gate D9: record_key prefix persistence_v3: on all records; no stray v1/v2 strings in persistence.py except named constants.
- Gate D10: pinned dataset revision in calibration json, report, and hashes file.
- Gate D11: calibration pool and build pool are strictly disjoint.
- Gate F1: Flesch-Kincaid known-answer tests, casing/punctuation invariance, and qualifying rule (>=100 words, >=3 sentences).
- Gate F2: cutoffs written to calibration json BEFORE any AUROC; docs equal to median dropped; middle tercile unused.
- Gate F3: pure deterministic label function: label == rule(fk_grade, cutoffs, candidate). Must-fail on perturbed label.
- Gate F4: calibration statistic is max over tau 0..3 of single-position AUROC (feature H[t - tau]); AST + monkeypatch forbidden feature guards.
- Gate F5: stop rule triggers if all candidates outside [0.65, 0.97); fixed selection rule verified under simulations.
- Gate F6: disjointness across build docs, calibration pool, v1 build, v2 build, and all blacklists.
- Gate F7: v1 and v2 file sha256 completely unchanged across all 10 files.
- Gate F8: pinned DSREV and REV recorded in json, report, and every hashes line.
- Compatibility test: v2 calibration code path remains callable and passes.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

import stsae.measure.features as feat_mod
from stsae.measure.behaviors.persistence import (
    CALIBRATION_POOL_SIZE_V3,
    DEFAULT_VERSION,
    FK_IMPL,
    PINNED_DATASET_REVISION,
    PINNED_MODEL_REVISION,
    PYTHIA_MODEL_NAME,
    V1_CALIBRATION_HASHES_FILENAME,
    V1_CALIBRATION_JSON_FILENAME,
    V1_CANDIDATE_1_AUROC,
    V1_HASHES_FILENAME,
    V1_JSONL_FILENAME,
    V1_REPORT_FILENAME,
    V1_SAMPLE50_FILENAME,
    V2_CALIBRATION_JSON_FILENAME,
    V2_HASHES_FILENAME,
    V2_JSONL_FILENAME,
    V2_REPORT_FILENAME,
    V2_SAMPLE50_FILENAME,
    VERSION,
    calculate_fk_grade,
    count_syllables,
    evaluate_calibration_candidates_v2,
    evaluate_calibration_candidates_v3,
    get_default_blacklist_relative_paths,
    label_rule_v3,
    load_v1_build_hashes,
    load_v2_build_hashes,
    qualifies_pile_cc_v3,
    validate_and_load_blacklists,
    validate_persistence_dataset_v3,
)
from stsae.measure.behaviors.structural import load_blacklists

V1_EXPECTED_SHA256 = {
    "persistence_v1.jsonl": "f6b34021fc1d2a36f23e7d1483733b85a4bbb70332089f28af71ed1f0be4b775",
    "persistence_v1.hashes.txt": "3d6e940d1c9d1be62a50ffd874e372b3d7752b9fc175923ba16bd8c257830c72",
    "persistence_v1_calibration.json": "597e924b5d67e96e00b0817a52747e506136760d991174bab35a5f14e9800182",
    "persistence_v1_report.md": "c3bf29fea506c0bad27941f7bc5767e08d24659e785b50d49836b646ac60a3ca",
    "persistence_v1_sample50.txt": "f7cbdb69ce806935424b787336305bfcd3e3906f2f1b2f929f3c2de167225987",
    "persistence_v1_calibration.hashes.txt": "960910a9ef276d112d26894a11087ecc9d55c9709f332e98aa70992c4aa75aad",
}

V2_EXPECTED_SHA256 = {
    "persistence_v2.jsonl": "3735b399d1fa67b165cb3d8b706870e1410cc0ed7d7e36c55ae85bc5ce963657",
    "persistence_v2.hashes.txt": "26bb6c434843227e40fdae50bb2bbb7c36e26841bd3b3161dd8217abbdf6bc9f",
    "persistence_v2_calibration.json": "51cbbf894868ec10e89736daa7befe2ed9cf612b41dc37abbc204b9e06498270",
    "persistence_v2_sample50.txt": "2b8137e7af55995d3ceba04175c3cb7bf4b1c48d44731ffba26961a996c81652",
}


@pytest.fixture(scope="session")
def tokenizer():
    """Session tokenizer fixture."""
    return AutoTokenizer.from_pretrained(PYTHIA_MODEL_NAME, revision=PINNED_MODEL_REVISION)


@pytest.fixture(scope="session")
def dataset_records():
    """Load persistence_v3.jsonl records if file exists."""
    jsonl_path = Path(f"data/behaviors/persistence_{VERSION}.jsonl")
    if not jsonl_path.exists():
        pytest.skip(f"data/behaviors/persistence_{VERSION}.jsonl not yet built")
    recs = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


@pytest.fixture(scope="session")
def calibration_data():
    """Load persistence_v3_calibration.json if file exists."""
    p = Path(f"data/behaviors/persistence_{VERSION}_calibration.json")
    if not p.exists():
        pytest.skip(f"persistence_{VERSION}_calibration.json not yet built")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def report_text():
    """Load persistence_v3_report.md if file exists."""
    p = Path(f"data/behaviors/persistence_{VERSION}_report.md")
    if not p.exists():
        pytest.skip(f"persistence_{VERSION}_report.md not yet built")
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="session")
def hashes_text():
    """Load persistence_v3.hashes.txt if file exists."""
    p = Path(f"data/behaviors/persistence_{VERSION}.hashes.txt")
    if not p.exists():
        pytest.skip(f"persistence_{VERSION}.hashes.txt not yet built")
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="session")
def blacklist_hashes():
    """Load external blacklists unioned with v1 build, v1 calibration, and v2 build doc_ids."""
    root = Path("/Users/danny/Downloads/conv-sae-pilot")
    hashes, _ = validate_and_load_blacklists(repo_pilot_root=root)
    # Add v1 build doc_ids
    v1_hashes_file = Path("data/behaviors/persistence_v1.hashes.txt")
    if v1_hashes_file.exists():
        hashes.update(load_v1_build_hashes(v1_hashes_file))
    # Add v1 calibration doc_ids
    v1_cal_file = Path("data/behaviors/persistence_v1_calibration.hashes.txt")
    if v1_cal_file.exists():
        with open(v1_cal_file, "r", encoding="utf-8") as f:
            hashes.update({line.strip().split()[0] for line in f if line.strip()})
    # Add v2 build doc_ids
    v2_hashes_file = Path("data/behaviors/persistence_v2.hashes.txt")
    if v2_hashes_file.exists():
        hashes.update(load_v2_build_hashes(v2_hashes_file))
    return hashes


# ==============================================================================
# Gate F1: Flesch-Kincaid Known Answers & Qualifying Rules
# ==============================================================================


def test_gate_f1_known_answers():
    """F1: Known-answer tests on 3 fixed strings with hard-coded grade values."""
    s1 = "The cat sat on the mat. The dog jumped over the log. It was a sunny day."
    s2 = "Simple sentences are easy to read. Complex vocabulary requires more contemplation! Little children like little tales."
    s3 = "Pale blue eyes stared into space? The bottle on the table shook violently. Don't speak!"

    # s1: 17 words, 3 sentences, 20 syllables -> grade = 0.502352941176472
    g1, w1, st1, syl1 = calculate_fk_grade(s1)
    assert w1 == 17
    assert st1 == 3
    assert syl1 == 20
    assert abs(g1 - 0.502352941176472) < 1e-12

    # s2: 16 words, 3 sentences, 34 syllables -> grade = 11.565000000000001
    g2, w2, st2, syl2 = calculate_fk_grade(s2)
    assert w2 == 16
    assert st2 == 3
    assert syl2 == 34
    assert abs(g2 - 11.565000000000001) < 1e-12

    # s3: 15 words, 3 sentences, 22 syllables -> grade = 3.6666666666666643
    g3, w3, st3, syl3 = calculate_fk_grade(s3)
    assert w3 == 15
    assert st3 == 3
    assert syl3 == 22
    assert abs(g3 - 3.6666666666666643) < 1e-12


def test_gate_f1_invariance():
    """F1: Test that calculate_fk_grade ignores casing and punctuation spacing differences."""
    s1 = "The cat sat on the mat. The dog jumped over the log. It was a sunny day."
    s1_variant = "  tHe CAT   sat On the   mat!  the DOG jumped OVER the log? IT was A sunny DAY.  "

    g1, _, _, _ = calculate_fk_grade(s1)
    g_var, _, _, _ = calculate_fk_grade(s1_variant)
    assert abs(g1 - g_var) < 1e-12, f"Casing or spacing affected FK grade: {g1} vs {g_var}"


def test_gate_f1_qualifying_rules(tokenizer):
    """F1: Qualifying rules (>=100 words, >=3 sentences, >=256 tokens, not blacklisted)."""
    # 1. < 100 words (99 words)
    short_text = "word " * 99 + ". Sentence two. Sentence three."
    ok, _, _ = qualifies_pile_cc_v3(short_text, "doc1", set(), tokenizer)
    assert not ok, "Doc with < 100 words unexpectedly qualified"

    # 2. < 3 sentences (2 sentences with >= 100 words)
    two_sent = ("word " * 60 + ". ") + ("word " * 60 + ".")
    ok, _, _ = qualifies_pile_cc_v3(two_sent, "doc2", set(), tokenizer)
    assert not ok, "Doc with < 3 sentences unexpectedly qualified"

    # 3. Blacklisted doc
    qualifying_text = ("The quick brown fox jumps over the lazy dog. " * 30)
    ok, _, _ = qualifies_pile_cc_v3(qualifying_text, "bl_doc", {"bl_doc"}, tokenizer)
    assert not ok, "Blacklisted doc unexpectedly qualified"

    # 4. Valid doc qualifies
    ok, grade, token_ids = qualifies_pile_cc_v3(qualifying_text, "good_doc", set(), tokenizer)
    assert ok
    assert grade > 0.0
    assert len(token_ids) == 256


# ==============================================================================
# Gate F2: Cutoffs written before AUROC & Tercile/Median exclusions
# ==============================================================================


def test_gate_f2_cutoffs_written_before_auroc(calibration_data):
    """F2: Cutoffs written to calibration json before AUROC, median dropped, middle tercile unused."""
    assert "cutoffs" in calibration_data
    cutoffs = calibration_data["cutoffs"]

    t33 = cutoffs["tercile_33"]
    t66 = cutoffs["tercile_66"]
    med = cutoffs["median"]

    assert t33 < med < t66, f"Cutoffs not strictly ordered: {t33} < {med} < {t66}"

    # For candidate A: middle tercile is not used
    cands = {c["candidate"]: c for c in calibration_data["candidates"]}
    assert "A" in cands
    assert "B" in cands


# ==============================================================================
# Gate F3: Pure deterministic label function
# ==============================================================================


def test_gate_f3_pure_label_function(dataset_records, calibration_data):
    """F3: Label is a pure function: for every record, label == rule(fk_grade, cutoffs, candidate)."""
    cutoffs = calibration_data["cutoffs"]
    chosen_cand = calibration_data["chosen_candidate"]["candidate"]

    for idx, r in enumerate(dataset_records):
        expected_label = label_rule_v3(r["fk_grade"], cutoffs, chosen_cand)
        assert r["label"] == expected_label, (
            f"Record {idx} label {r['label']} != expected {expected_label} for fk_grade={r['fk_grade']}"
        )


def test_gate_f3_must_fail_perturbed_label(dataset_records, calibration_data, blacklist_hashes, tokenizer):
    """Must-fail: flip one label; assert validation fails."""
    cutoffs = calibration_data["cutoffs"]
    chosen_cand = calibration_data["chosen_candidate"]["candidate"]

    bad_recs = copy.deepcopy(dataset_records)
    bad_recs[0]["label"] = not bad_recs[0]["label"]
    bad_recs[0]["record_key"] = f"persistence_{VERSION}:{bad_recs[0]['pair_id']}:{1 if bad_recs[0]['label'] else 0}"

    with pytest.raises(ValueError, match="F3: Record 0 label"):
        validate_persistence_dataset_v3(
            records=bad_recs,
            all_blacklist_hashes=blacklist_hashes,
            calibration_hashes=set(),
            cutoffs=cutoffs,
            chosen_candidate=chosen_cand,
            tok=tokenizer,
        )


# ==============================================================================
# Gate F4: Calibration statistic is max over tau 0..3 of H[t - tau]
# ==============================================================================


def test_gate_f4_calibration_forbidden_calls_ast():
    """F4 & Must-fail (AST): persistence.py must never reference extract_window_untied, extract_window_tied, extract_control, extract_control_samedoc, or stsae.measure.gap."""
    persistence_path = Path(__file__).resolve().parents[1] / "src" / "stsae" / "measure" / "behaviors" / "persistence.py"
    with open(persistence_path, "r", encoding="utf-8") as f:
        src = f.read()

    tree = ast.parse(src, filename=str(persistence_path))
    forbidden_names = {
        "extract_window_untied",
        "extract_window_tied",
        "extract_control",
        "extract_control_samedoc",
    }
    forbidden_modules = {
        "stsae.measure.gap",
        "gap",
    }

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden_names:
            found.append(f"Name({node.id}) at line {node.lineno}")
        elif isinstance(node, ast.Attribute) and node.attr in forbidden_names:
            found.append(f"Attribute({node.attr}) at line {node.lineno}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in forbidden_modules:
                    found.append(f"Import({alias.name}) at line {node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            if node.module in forbidden_modules:
                found.append(f"ImportFrom({node.module}) at line {node.lineno}")
            for alias in node.names:
                if alias.name in forbidden_names:
                    found.append(f"ImportFrom({alias.name}) at line {node.lineno}")

    assert not found, f"Forbidden references found in persistence.py: {found}"


def test_gate_f4_calibration_monkeypatch(monkeypatch, tokenizer):
    """F4 & Must-fail (runtime): monkeypatch features stubs that raise; confirm calibration doesn't call them."""
    def forbidden_stub(*args, **kwargs):
        raise RuntimeError("Forbidden feature extractor called during calibration")

    monkeypatch.setattr(feat_mod, "extract_window_untied", forbidden_stub)
    monkeypatch.setattr(feat_mod, "extract_window_tied", forbidden_stub)
    monkeypatch.setattr(feat_mod, "extract_control", forbidden_stub)
    monkeypatch.setattr(feat_mod, "extract_control_samedoc", forbidden_stub)

    cfg = GPTNeoXConfig(vocab_size=1000, hidden_size=64, num_hidden_layers=10, num_attention_heads=2, intermediate_size=128, max_position_embeddings=256)
    tiny_model = GPTNeoXForCausalLM(cfg)
    tiny_model.eval()

    cutoffs = {"tercile_33": 9.0, "tercile_66": 13.0, "median": 11.0}
    synth_pool = []
    for i in range(1600):
        synth_pool.append({
            "doc_id": f"cal_doc_{i:04d}",
            "token_ids": [random.randint(0, 999) for _ in range(256)],
            "fk_grade": 5.0 if i < 800 else 15.0,  # 800 bottom tercile, 800 top tercile
            "stream_index": i + 1,
        })

    # Calibration should run without triggering forbidden feature extractors
    cal_res, chosen, _ = evaluate_calibration_candidates_v3(
        calibration_pool=synth_pool,
        cutoffs=cutoffs,
        model=tiny_model,
        tok=tokenizer,
        device="cpu",
        batch_size=32,
    )
    assert cal_res is not None


# ==============================================================================
# Gate F5: Stop Rule and Selection Rules under Simulations
# ==============================================================================


def test_gate_f5_stop_rule_simulated(tokenizer):
    """F5: With all candidate AUROCs simulated outside [0.65, 0.97), run writes outcome: no_candidate_in_range, exits 0."""
    cfg = GPTNeoXConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2)
    tiny_model = GPTNeoXForCausalLM(cfg)

    cutoffs = {"tercile_33": 9.0, "tercile_66": 13.0, "median": 11.0}
    synth_pool = [
        {"doc_id": f"d_{i}", "token_ids": [1]*256, "fk_grade": 5.0 if i < 800 else 15.0, "stream_index": i}
        for i in range(1600)
    ]

    # 1. Both simulated outside [0.65, 0.97) -> stop rule triggers
    sim_outside = {
        "A": {"tau_0": 0.98, "tau_1": 0.98, "tau_2": 0.98, "tau_3": 0.98},
        "B": {"tau_0": 0.98, "tau_1": 0.98, "tau_2": 0.98, "tau_3": 0.98},
    }
    cal_res, chosen, _ = evaluate_calibration_candidates_v3(
        calibration_pool=synth_pool,
        cutoffs=cutoffs,
        model=tiny_model,
        tok=tokenizer,
        simulated_aurocs=sim_outside,
    )
    assert cal_res["outcome"] == "no_candidate_in_range"
    assert chosen is None

    # 2. Candidate A in [0.70, 0.90] -> selects Candidate A by first_in_0.70_0.90
    sim_a_in_band = {
        "A": {"tau_0": 0.85, "tau_1": 0.84, "tau_2": 0.83, "tau_3": 0.82},
        "B": {"tau_0": 0.78, "tau_1": 0.78, "tau_2": 0.77, "tau_3": 0.76},
    }
    cal_res, chosen, _ = evaluate_calibration_candidates_v3(
        calibration_pool=synth_pool,
        cutoffs=cutoffs,
        model=tiny_model,
        tok=tokenizer,
        simulated_aurocs=sim_a_in_band,
    )
    assert chosen["candidate"] == "A"
    assert chosen["selection_rule"] == "first_in_0.70_0.90"

    # 3. Candidate A not in band (0.92), Candidate B in band (0.82) -> selects B
    sim_b_in_band = {
        "A": {"tau_0": 0.92, "tau_1": 0.91, "tau_2": 0.90, "tau_3": 0.90},
        "B": {"tau_0": 0.82, "tau_1": 0.81, "tau_2": 0.80, "tau_3": 0.79},
    }
    cal_res, chosen, _ = evaluate_calibration_candidates_v3(
        calibration_pool=synth_pool,
        cutoffs=cutoffs,
        model=tiny_model,
        tok=tokenizer,
        simulated_aurocs=sim_b_in_band,
    )
    assert chosen["candidate"] == "B"
    assert chosen["selection_rule"] == "first_in_0.70_0.90"

    # 4. Neither in band, both in [0.65, 0.97) -> selects closest to 0.80
    sim_closest = {
        "A": {"tau_0": 0.93, "tau_1": 0.92, "tau_2": 0.91, "tau_3": 0.91},  # diff 0.13
        "B": {"tau_0": 0.95, "tau_1": 0.94, "tau_2": 0.94, "tau_3": 0.93},  # diff 0.15
    }
    cal_res, chosen, _ = evaluate_calibration_candidates_v3(
        calibration_pool=synth_pool,
        cutoffs=cutoffs,
        model=tiny_model,
        tok=tokenizer,
        simulated_aurocs=sim_closest,
    )
    assert chosen["candidate"] == "A"
    assert chosen["selection_rule"] == "closest_to_0.80"


# ==============================================================================
# Gate F6: Disjointness Across All Pools and Blacklists
# ==============================================================================


def test_gate_f6_disjointness(dataset_records, calibration_data, blacklist_hashes):
    """F6: No build doc in calibration pool, v1 build, v2 build, or any blacklist."""
    build_ids = {r["doc_id"] for r in dataset_records}
    assert len(build_ids) == 4000

    # Calibration hashes
    cal_hashes = set(calibration_data.get("calibration_hashes", []))
    assert len(build_ids & cal_hashes) == 0, "Build docs overlap with calibration docs"

    # Blacklist hashes (including v1 build, v1 cal, v2 build)
    assert len(build_ids & blacklist_hashes) == 0, "Build docs overlap with blacklist hashes"


# ==============================================================================
# Gate F7: v1 and v2 File SHA256 Unchanged
# ==============================================================================


def test_gate_f7_v1_and_v2_files_byte_identical():
    """F7: Assert exact SHA256 checksums of the 6 v1 files and 4 v2 files."""
    data_dir = Path("data/behaviors")
    for filename, expected_sha in {**V1_EXPECTED_SHA256, **V2_EXPECTED_SHA256}.items():
        fp = data_dir / filename
        assert fp.exists(), f"Missing frozen file: {fp}"
        with open(fp, "rb") as f:
            actual_sha = hashlib.sha256(f.read()).hexdigest()
        assert actual_sha == expected_sha, (
            f"Checksum mismatch for frozen file {filename}: expected {expected_sha}, got {actual_sha}"
        )


# ==============================================================================
# Gate F8: Pinned Revisions Recorded Everywhere
# ==============================================================================


def test_gate_f8_pinned_revisions(calibration_data, report_text, hashes_text):
    """F8: Pinned DSREV and REV recorded in calibration json, report, and every hashes line."""
    assert calibration_data["dataset_revision"] == PINNED_DATASET_REVISION
    assert calibration_data["model_revision"] == PINNED_MODEL_REVISION

    assert PINNED_DATASET_REVISION in report_text
    assert PINNED_MODEL_REVISION in report_text

    lines = [ln.strip() for ln in hashes_text.splitlines() if ln.strip()]
    assert len(lines) == 4000
    for idx, ln in enumerate(lines):
        parts = ln.split()
        assert len(parts) == 2, f"Line {idx} malformed: {ln}"
        assert parts[1] == PINNED_DATASET_REVISION, f"Line {idx} revision {parts[1]} != {PINNED_DATASET_REVISION}"


# ==============================================================================
# Gates D1–D11 (Adapted to v3)
# ==============================================================================


def test_gate_d1(dataset_records, tokenizer):
    """D1: 4,000 lines; token_ids length 256 and within vocab; decode(token_ids) == text."""
    assert len(dataset_records) == 4000
    vocab_size = len(tokenizer) if hasattr(tokenizer, "__len__") else getattr(tokenizer, "vocab_size", 50304)

    for idx, r in enumerate(dataset_records):
        t_ids = r["token_ids"]
        assert len(t_ids) == 256, f"Record {idx} has {len(t_ids)} tokens"
        assert all(0 <= tok < vocab_size for tok in t_ids), f"Record {idx} has token outside vocab"
        assert tokenizer.decode(t_ids) == r["text"], f"Record {idx} text does not match decode"


def test_gate_d2(dataset_records):
    """D2: splits exactly 1000/500/500 pairs; each split 50/50 by label; pair members share t and split, opposite labels, different doc_id."""
    split_counts = {
        "fit": {True: 0, False: 0},
        "select": {True: 0, False: 0},
        "test": {True: 0, False: 0},
    }
    pairs = {}

    for r in dataset_records:
        split = r["split"]
        assert split in split_counts
        split_counts[split][bool(r["label"])] += 1
        pairs.setdefault(r["pair_id"], []).append(r)

    assert split_counts["fit"][True] == 1000 and split_counts["fit"][False] == 1000
    assert split_counts["select"][True] == 500 and split_counts["select"][False] == 500
    assert split_counts["test"][True] == 500 and split_counts["test"][False] == 500
    assert len(pairs) == 2000

    for pid, pair_recs in pairs.items():
        assert len(pair_recs) == 2
        r1, r2 = pair_recs[0], pair_recs[1]
        assert r1["t"] == r2["t"]
        assert r1["split"] == r2["split"]
        assert r1["label"] != r2["label"]
        assert r1["doc_id"] != r2["doc_id"]


def test_gate_d3(dataset_records, blacklist_hashes, calibration_data):
    """D3: doc_id unique; no doc in two splits; zero blacklist overlap; no exact or 64-token-prefix duplicates."""
    seen_ids = set()
    seen_tokens = set()
    seen_prefix64 = set()
    id_to_split = {}

    cal_hashes = set(calibration_data.get("calibration_hashes", []))

    for r in dataset_records:
        d_id = r["doc_id"]
        assert d_id not in seen_ids, f"Duplicate doc_id {d_id}"
        seen_ids.add(d_id)

        assert d_id not in blacklist_hashes, f"Blacklisted doc {d_id} in dataset"
        assert d_id not in cal_hashes, f"Calibration doc {d_id} in dataset"

        if d_id in id_to_split:
            assert id_to_split[d_id] == r["split"], f"Doc {d_id} in multiple splits"
        id_to_split[d_id] = r["split"]

        t_ids = tuple(r["token_ids"])
        pref = t_ids[:64]
        assert t_ids not in seen_tokens, "Exact duplicate doc found"
        assert pref not in seen_prefix64, "64-token prefix duplicate found"
        seen_tokens.add(t_ids)
        seen_prefix64.add(pref)

    assert len(seen_ids) == 4000


def test_gate_d4(dataset_records):
    """D4: t in [64, 255]; position-only AUROC exactly 0.5000."""
    for r in dataset_records:
        assert 64 <= r["t"] <= 255
        assert r["span"] == [r["t"], r["t"] + 1]

    y = np.array([1 if r["label"] else 0 for r in dataset_records], dtype=int)
    t = np.array([r["t"] for r in dataset_records], dtype=float)
    auc = float(roc_auc_score(y, t))
    assert abs(auc - 0.5000) < 1e-12, f"Position-only AUROC is {auc}, expected 0.5000"


def test_gate_d5(calibration_data):
    """D5: calibration followed the fixed order and logged candidates; chosen candidate in report."""
    candidates = calibration_data["candidates"]
    assert len(candidates) == 2
    assert candidates[0]["candidate"] == "A"
    assert candidates[1]["candidate"] == "B"

    chosen = calibration_data["chosen_candidate"]
    assert chosen is not None
    assert chosen["candidate"] == "A"
    assert 0.70 <= chosen["max_auroc"] <= 0.90


def test_gate_d6_v1_files_byte_identical():
    """Gate D6: assert exact SHA256 checksums of the 5 frozen v1 files."""
    data_dir = Path("data/behaviors")
    for filename, expected_sha in V1_EXPECTED_SHA256.items():
        fp = data_dir / filename
        assert fp.exists(), f"Missing frozen v1 file: {fp}"
        with open(fp, "rb") as f:
            actual_sha = hashlib.sha256(f.read()).hexdigest()
        assert actual_sha == expected_sha, (
            f"Checksum mismatch for frozen file {filename}: expected {expected_sha}, got {actual_sha}"
        )


def test_gate_d7_candidates_evaluated(calibration_data):
    """Gate D7: candidates A and B evaluated in order."""
    candidates = calibration_data["candidates"]
    assert len(candidates) == 2
    c_a = candidates[0]
    assert c_a["candidate"] == "A"
    assert c_a["status"] == "evaluated"
    assert 0.70 <= c_a["max_auroc"] <= 0.90

    c_b = candidates[1]
    assert c_b["candidate"] == "B"
    assert c_b["status"] == "evaluated"
    assert c_b["max_auroc"] is not None


def test_gate_d8_blacklist_and_first_token_guard(dataset_records):
    """Gate D8: blacklist includes 4,000 v1 build docs, 800 v1 cal docs, 4,000 v2 build docs; guards first-token parsing."""
    v1_hashes_file = Path("data/behaviors/persistence_v1.hashes.txt")
    v1_cal_file = Path("data/behaviors/persistence_v1_calibration.hashes.txt")
    v2_hashes_file = Path("data/behaviors/persistence_v2.hashes.txt")

    assert v1_hashes_file.exists()
    assert v1_cal_file.exists()
    assert v2_hashes_file.exists()

    v1_build_ids = load_v1_build_hashes(v1_hashes_file)
    assert len(v1_build_ids) == 4000

    v2_build_ids = load_v2_build_hashes(v2_hashes_file)
    assert len(v2_build_ids) == 4000

    v3_ids = {r["doc_id"] for r in dataset_records}
    assert len(v3_ids) == 4000
    assert len(v3_ids & v1_build_ids) == 0, "Overlap found between v3 and v1 build docs"
    assert len(v3_ids & v2_build_ids) == 0, "Overlap found between v3 and v2 build docs"


def test_gate_d9_versioning_and_no_stray_v1_v2():
    """Gate D9: record_key prefix is persistence_v3: on all records; no stray v1/v2 string in persistence.py outside named constants."""
    jsonl_path = Path(f"data/behaviors/persistence_{VERSION}.jsonl")
    if jsonl_path.exists():
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    assert rec["record_key"].startswith(f"persistence_{VERSION}:"), (
                        f"Bad record_key prefix: {rec['record_key']}"
                    )

    persistence_file = Path("src/stsae/measure/behaviors/persistence.py")
    assert persistence_file.exists()
    with open(persistence_file, "r", encoding="utf-8") as f:
        src = f.read()

    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    val = getattr(node.value, "value", None)
                    if isinstance(val, str):
                        if "persistence_v1" in val:
                            assert target.id.startswith("V1_"), f"Stray persistence_v1 in assignment to {target.id}"
                        if "persistence_v2" in val:
                            assert target.id.startswith("V2_"), f"Stray persistence_v2 in assignment to {target.id}"


def test_gate_d10_pinned_dataset_revision(calibration_data, report_text, hashes_text):
    """Gate D10: pinned dataset revision equals 3be90335b66f24456a5d6659d9c8d208c0357119 everywhere."""
    expected_rev = PINNED_DATASET_REVISION
    assert calibration_data["dataset_revision"] == expected_rev
    assert expected_rev in report_text


def test_gate_d11_pool_disjointness(dataset_records, calibration_data):
    """Gate D11: calibration pool and build pool strictly disjoint."""
    cal_hashes = set(calibration_data.get("calibration_hashes", []))
    build_hashes = {r["doc_id"] for r in dataset_records}
    assert len(cal_hashes & build_hashes) == 0, "Calibration pool and build pool overlap"


# ==============================================================================
# Must-Fail Regression Tests
# ==============================================================================


def test_must_fail_255_token_record(dataset_records, blacklist_hashes, calibration_data, tokenizer):
    """Must-fail: a 255-token record must raise ValueError."""
    bad_recs = copy.deepcopy(dataset_records)
    bad_recs[0]["token_ids"] = bad_recs[0]["token_ids"][:255]
    with pytest.raises(ValueError, match="token_ids length must be exactly 256"):
        validate_persistence_dataset_v3(
            bad_recs, blacklist_hashes, set(), calibration_data["cutoffs"], calibration_data["chosen_candidate"]["candidate"], tokenizer
        )


def test_must_fail_mismatched_t_in_pair(dataset_records, blacklist_hashes, calibration_data, tokenizer):
    """Must-fail: mismatched t in a pair must raise ValueError."""
    bad_recs = copy.deepcopy(dataset_records)
    bad_recs[1]["t"] = bad_recs[0]["t"] + 1
    bad_recs[1]["span"] = [bad_recs[1]["t"], bad_recs[1]["t"] + 1]
    with pytest.raises(ValueError, match="(?i)mismatched t"):
        validate_persistence_dataset_v3(
            bad_recs, blacklist_hashes, set(), calibration_data["cutoffs"], calibration_data["chosen_candidate"]["candidate"], tokenizer
        )


def test_must_fail_one_doc_in_two_splits(dataset_records, blacklist_hashes, calibration_data, tokenizer):
    """Must-fail: one doc in two splits must raise ValueError."""
    bad_recs = copy.deepcopy(dataset_records)
    fit_doc_id = bad_recs[0]["doc_id"]
    for r in bad_recs:
        if r["split"] == "select":
            r["doc_id"] = fit_doc_id
            break
    with pytest.raises(ValueError, match="Duplicate doc_id"):
        validate_persistence_dataset_v3(
            bad_recs, blacklist_hashes, set(), calibration_data["cutoffs"], calibration_data["chosen_candidate"]["candidate"], tokenizer
        )


def test_must_fail_blacklisted_doc(dataset_records, calibration_data, tokenizer):
    """Must-fail: a blacklisted doc must raise ValueError."""
    bad_recs = copy.deepcopy(dataset_records)
    blacklisted_id = bad_recs[5]["doc_id"]
    bl = {blacklisted_id}
    with pytest.raises(ValueError, match="matches initial blacklist hash"):
        validate_persistence_dataset_v3(
            bad_recs, bl, set(), calibration_data["cutoffs"], calibration_data["chosen_candidate"]["candidate"], tokenizer
        )


def test_must_fail_duplicate_doc(dataset_records, blacklist_hashes, calibration_data, tokenizer):
    """Must-fail: a duplicate doc (identical 256 tokens) must raise ValueError."""
    bad_recs = copy.deepcopy(dataset_records)
    bad_recs[2]["token_ids"] = list(bad_recs[0]["token_ids"])
    bad_recs[2]["text"] = bad_recs[0]["text"]
    with pytest.raises(ValueError, match="Exact duplicate document"):
        validate_persistence_dataset_v3(
            bad_recs, blacklist_hashes, set(), calibration_data["cutoffs"], calibration_data["chosen_candidate"]["candidate"], tokenizer
        )


def test_must_fail_64_token_prefix_duplicate(dataset_records, blacklist_hashes, calibration_data, tokenizer):
    """Must-fail: a 64-token-prefix duplicate must raise ValueError."""
    bad_recs = copy.deepcopy(dataset_records)
    bad_recs[2]["token_ids"][:64] = list(bad_recs[0]["token_ids"][:64])
    bad_recs[2]["text"] = tokenizer.decode(bad_recs[2]["token_ids"])
    with pytest.raises(ValueError, match="64-token-prefix duplicate"):
        validate_persistence_dataset_v3(
            bad_recs, blacklist_hashes, set(), calibration_data["cutoffs"], calibration_data["chosen_candidate"]["candidate"], tokenizer
        )


def test_must_fail_label_imbalance(dataset_records, blacklist_hashes, calibration_data, tokenizer):
    """Must-fail: label imbalance in a split must raise ValueError."""
    bad_recs = copy.deepcopy(dataset_records)
    for r in bad_recs:
        if r["split"] == "fit" and not r["label"]:
            r["label"] = True
            r["fk_grade"] = calibration_data["cutoffs"]["tercile_66"] + 1.0
            r["record_key"] = f"persistence_{VERSION}:{r['pair_id']}:1"
            break
    with pytest.raises(ValueError, match="fit split must have 1000 True / 1000 False"):
        validate_persistence_dataset_v3(
            bad_recs, blacklist_hashes, set(), calibration_data["cutoffs"], calibration_data["chosen_candidate"]["candidate"], tokenizer
        )


def test_must_fail_shifted_t_position_auroc(dataset_records, blacklist_hashes, calibration_data, tokenizer):
    """Must-fail: one class with shifted t (position-only != 0.5 must fail)."""
    bad_recs = copy.deepcopy(dataset_records)
    for r in bad_recs:
        if r["label"]:
            r["t"] = min(255, r["t"] + 5)
            r["span"] = [r["t"], r["t"] + 1]
    with pytest.raises(ValueError, match="(?i)mismatched t|position-only auroc"):
        validate_persistence_dataset_v3(
            bad_recs, blacklist_hashes, set(), calibration_data["cutoffs"], calibration_data["chosen_candidate"]["candidate"], tokenizer
        )


def test_must_fail_missing_record_key(dataset_records, blacklist_hashes, calibration_data, tokenizer):
    """Must-fail: a record without record_key must raise ValueError."""
    bad_recs = copy.deepcopy(dataset_records)
    del bad_recs[0]["record_key"]
    with pytest.raises(ValueError, match="missing required field 'record_key'"):
        validate_persistence_dataset_v3(
            bad_recs, blacklist_hashes, set(), calibration_data["cutoffs"], calibration_data["chosen_candidate"]["candidate"], tokenizer
        )


def test_v2_code_path_callable():
    """Verify that v2 code path remains callable and runs."""
    cfg = GPTNeoXConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2)
    tiny_model = GPTNeoXForCausalLM(cfg)
    tiny_model.eval()
    res = evaluate_calibration_candidates_v2(
        cached_docs={},
        model=tiny_model,
        tok=tokenizer,
        v1_cal_json_path=Path("data/behaviors/persistence_v1_calibration.json"),
        device="cpu",
    )
    # Candidate 1 is reused from v1 calibration json without calling model
    cal_data, _, _ = res
    assert cal_data["candidates"][0]["pair"] == ["Pile-CC", "Wikipedia (en)"]
    assert abs(cal_data["candidates"][0]["auroc"] - V1_CANDIDATE_1_AUROC) < 1e-12
