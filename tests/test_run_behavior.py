"""Unit and gate tests for the per-behavior probe runner (R1, R2, R3, R4).

Tests RecordBatch building, field mappings, count validation, dryrun mode (no AUROC leak, no TEST_READ),
final mode refusals (missing FREEZE, dirty tree, existing TEST_READ, manifest mismatch),
and end-to-end integration: extractor -> runner final -> gap.py analyze_metadata.
"""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path
import hashlib
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from stsae.measure import gap
from stsae.measure.extract import (
    FROZEN_DATASET_SHA256,
    compute_file_sha256,
    extract_activations,
)
from stsae.measure.extract import DATASET_PROVENANCE_TABLE, extract_activations
from stsae.measure.features import RecordBatch
from stsae.measure.run_behavior import (
    DOCUMENTED_SPLIT_COUNTS,
    check_git_clean_src_configs,
    load_behavior_dataset,
    run_behavior,
)


@pytest.fixture(scope="module")
def tiny_model() -> torch.nn.Module:
    """Tiny GPTNeoX model for synthetic activation extraction."""
    config = GPTNeoXConfig(
        vocab_size=500,
        hidden_size=64,
        num_hidden_layers=12,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=512,
        use_cache=False,
        torch_dtype="float32",
    )
    return GPTNeoXForCausalLM(config).to(torch.float32).eval()


def make_valid_freeze_data(
    freeze_id: str = "v1",
    behavior: str | list[str] = "structural",
    sha: str | dict[str, str] | None = None,
    hooks: list[int] | None = None,
) -> dict[str, Any]:
    """Build a complete, schema-compliant FREEZE dictionary for tests."""
    if hooks is None:
        hooks = [0, 4, 9, 11]
    behaviors = [behavior] if isinstance(behavior, str) else list(behavior)
    if isinstance(sha, dict):
        sha_map = sha
    elif isinstance(sha, str):
        sha_map = {behaviors[0]: sha}
    else:
        sha_map = {b: "placeholder_sha" for b in behaviors}

    prov: dict[str, dict[str, str]] = {}
    for b in behaviors:
        base_prov = dict(DATASET_PROVENANCE_TABLE.get(b, {}))
        base_prov["jsonl_sha256"] = sha_map.get(b, "placeholder_sha")
        # Ensure non-unknown for testing
        if base_prov.get("source_repo") == "UNKNOWN":
            base_prov["source_repo"] = "test_repo"
        if base_prov.get("config") == "UNKNOWN":
            base_prov["config"] = "default"
        if base_prov.get("built_utc") == "UNKNOWN":
            base_prov["built_utc"] = "2026-11-06"
        prov[b] = base_prov

    return {
        "freeze_id": freeze_id,
        "model_name": "EleutherAI/pythia-160m",
        "model_revision": "random-init-test",
        "model_commit_sha": "random-init-test",
        "dtype": "float32",
        "hooks": hooks,
        "k_values": [2, 4, 6, 8],
        "tau_max": 7,
        "verdict_rules_version": "v2",
        "behaviors": behaviors,
        "run_id_prefix": "s1",
        "seed": 42,
        "expected_dataset_sha256": sha_map,
        "g_min_p": 15,
        "primary_family": ["structural", "entities"],
        "bh_family": ["G_K2", "G_K6", "G_K8", "S_K4"],
        "dataset_provenance": prov,
    }


def freeze_synthetic_input(monkeypatch: pytest.MonkeyPatch, behavior: str, sha: str) -> None:
    """Make a synthetic fixture stand in for the *frozen* input, not an audited override.

    `extract_activations` records the real dataset provenance only when the input
    sha equals the frozen one; an audited `--expected-sha256` override is written
    as all-UNKNOWN on purpose (#118), and final mode refuses UNKNOWN provenance.
    A test that needs a final read therefore has to pin the frozen sha, because
    an override can never produce one. See test_extract.py's E-OVR gate.
    """
    monkeypatch.setitem(FROZEN_DATASET_SHA256, behavior, sha)


def make_synthetic_jsonl_dataset(
    path: Path,
    behavior: str,
    n_pairs_per_split: int = 10,
    seed: int = 42,
) -> str:
    """Generate minimal valid jsonl dataset for tests."""
    rng = np.random.RandomState(seed)
    records = []
    splits = ["fit", "select", "test"]

    pair_counter = 1
    quad_counter = 1
    for sp in splits:
        for p in range(n_pairs_per_split):
            pid = pair_counter
            pair_counter += 1
            t_val = 100
            doc_id_pos = f"{sp}_doc_{p}_pos"
            doc_id_neg = f"{sp}_doc_{p}_pos" if behavior == "structural" else f"{sp}_doc_{p}_neg"

            tokens_pos = rng.randint(10, 500, size=256).tolist()
            tokens_neg = rng.randint(10, 500, size=256).tolist()

            rec_pos = {
                "text": f"{sp} pair {p} pos",
                "token_ids": tokens_pos,
                "label": True,
                "split": sp,
                "pair_id": pid,
                "doc_id": doc_id_pos,
                "t": t_val,
                "behavior": behavior,
                "o": 50,
                "c": 80,
                "quad_id": quad_counter,
                "switch_index": t_val,
                "source_article_id": f"art_{p}",
                "prefix_article_id": f"pref_{p}",
                "suffix_article_id": f"suff_{p}",
                "cell": "en_fr",
            }
            rec_neg = {
                "text": f"{sp} pair {p} neg",
                "token_ids": tokens_neg,
                "label": False,
                "split": sp,
                "pair_id": pid,
                "doc_id": doc_id_neg,
                "t": t_val,
                "behavior": behavior,
                "o": 50,
                "c": 80,
                "quad_id": quad_counter,
                "switch_index": t_val,
                "source_article_id": f"art_{p}",
                "prefix_article_id": f"pref_{p}",
                "suffix_article_id": f"suff_{p}",
                "cell": "en_en",
            }
            if behavior == "persistence":
                rec_pos["record_key"] = f"persistence_v3:{pid}:1"
                rec_neg["record_key"] = f"persistence_v3:{pid}:0"
            records.extend([rec_pos, rec_neg])
            if (p + 1) % 2 == 0:
                quad_counter += 1

    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    return compute_file_sha256(path)


# ============================================================================
# R1: Runner builds RecordBatches matching fixture jsonl
# ============================================================================


def test_r1_record_batches_match_fixture_fields(tmp_path: Path):
    """R1: RecordBatches fields match jsonl (t, y, split, cluster, unique record_key, meta for langswitch)."""
    # 1. Structural
    path_str = tmp_path / "str.jsonl"
    make_synthetic_jsonl_dataset(path_str, "structural", n_pairs_per_split=4)
    t, y, sp, cl, pr, rk, exc, meta = load_behavior_dataset("structural", path_str, check_documented_counts=False)

    assert len(t) == 24
    assert set(y) == {0, 1}
    assert exc is not None and len(exc) == 24
    assert exc[0] == {50, 80}
    assert meta is None
    assert len(set(rk)) == 24
    # Structural cluster unit = doc_id
    assert cl[0] == "fit_doc_0_pos"
    assert cl[1] == "fit_doc_0_pos"  # Both pair records share doc_id

    # 2. Entities
    path_ent = tmp_path / "ent.jsonl"
    make_synthetic_jsonl_dataset(path_ent, "entities", n_pairs_per_split=4)
    t, y, sp, cl, pr, rk, exc, meta = load_behavior_dataset("entities", path_ent, check_documented_counts=False)
    assert len(t) == 24
    assert exc is None
    assert meta is None
    assert len(set(rk)) == 24
    # Entities cluster unit = own record's doc_id (pairs NOT merged)
    assert cl[0] == "fit_doc_0_pos"
    assert cl[1] == "fit_doc_0_neg"

    # 3. Langswitch
    path_ls = tmp_path / "ls.jsonl"
    make_synthetic_jsonl_dataset(path_ls, "langswitch", n_pairs_per_split=4)
    t, y, sp, cl, pr, rk, exc, meta = load_behavior_dataset("langswitch", path_ls, check_documented_counts=False)
    assert len(t) == 24
    assert exc is None
    assert meta is not None and len(meta) == 24
    assert len(set(rk)) == 24
    # Langswitch cluster unit = quad_id
    assert cl[0].startswith("quad_")
    # Meta contains both quad_id and source_article_id on every record
    for m in meta:
        assert "quad_id" in m and "source_article_id" in m


def test_r1_must_fail_tampered_array(tiny_model: torch.nn.Module, tmp_path: Path):
    """MUST-FAIL: tampered activation array fails sha256 check against manifest."""
    data_path = tmp_path / "data.jsonl"
    sha = make_synthetic_jsonl_dataset(data_path, "structural", n_pairs_per_split=4)
    out_dir = tmp_path / "acts"

    extract_activations(
        behavior="structural",
        hooks=[0, 1],
        run_id="run_tamper",
        out_dir=out_dir,
        batch_size=4,
        input_file=data_path,
        model=tiny_model,
        expected_sha256=sha,
    )

    acts_dir = out_dir / "run_tamper" / "structural"
    hs1_file = acts_dir / "hs1.npy"

    # Tamper with the array bytes
    with open(hs1_file, "r+b") as f:
        f.seek(100)
        f.write(b"\xff\xff\xff\xff")

    with pytest.raises(ValueError, match="sha256 does not match manifest"):
        run_behavior(
            behavior="structural",
            acts_dir=acts_dir,
            l8_hook=1,
            l0_hook=0,
            mode="dryrun",
            input_file=data_path,
            check_documented_counts=False,
        )


def test_r1_must_fail_count_mismatch(tmp_path: Path):
    """MUST-FAIL: count mismatch against documented counts raises ValueError."""
    data_path = tmp_path / "data.jsonl"
    make_synthetic_jsonl_dataset(data_path, "structural", n_pairs_per_split=4)

    with pytest.raises(ValueError, match="Count mismatch for behavior 'structural'"):
        load_behavior_dataset("structural", data_path, check_documented_counts=True)


def test_r1_must_fail_duplicate_record_key(tmp_path: Path):
    """MUST-FAIL: duplicate record_key in jsonl raises ValueError."""
    data_path = tmp_path / "dup.jsonl"
    recs = [
        {"token_ids": [1] * 256, "label": True, "split": "fit", "pair_id": 1, "doc_id": "d1", "t": 50, "o": 10, "c": 20, "record_key": "k1"},
        {"token_ids": [1] * 256, "label": False, "split": "fit", "pair_id": 1, "doc_id": "d1", "t": 50, "o": 10, "c": 20, "record_key": "k1"},
    ]
    with open(data_path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    with pytest.raises(ValueError, match="Duplicate record keys detected"):
        load_behavior_dataset("structural", data_path, check_documented_counts=False)


def test_r1_must_fail_partial_meta_record(tmp_path: Path):
    """MUST-FAIL: record missing article identifier in langswitch raises KeyError."""
    data_path = tmp_path / "bad_meta.jsonl"
    recs = [
        {"token_ids": [1] * 256, "label": True, "split": "fit", "pair_id": 1, "quad_id": 1, "switch_index": 50},
    ]
    with open(data_path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    with pytest.raises(KeyError, match="missing article identifier for source_article_id"):
        load_behavior_dataset("langswitch", data_path, check_documented_counts=False)


# ============================================================================
# R2: Dryrun prints no AUROC and never writes TEST_READ
# ============================================================================


def test_r2_dryrun_prints_no_auroc_and_never_writes_test_read(tiny_model: torch.nn.Module, tmp_path: Path):
    """R2: mode dryrun prints ONLY counts/shapes/flags, NO AUROC numbers, and never calls score_test."""
    data_path = tmp_path / "data.jsonl"
    sha = make_synthetic_jsonl_dataset(data_path, "structural", n_pairs_per_split=6)
    out_dir = tmp_path / "acts"

    extract_activations(
        behavior="structural",
        hooks=[0, 1],
        run_id="run_dry",
        out_dir=out_dir,
        batch_size=4,
        input_file=data_path,
        model=tiny_model,
        expected_sha256=sha,
    )

    acts_dir = out_dir / "run_dry" / "structural"
    runs_dir = tmp_path / "runs"

    # Capture stdout
    stdout_buf = io.StringIO()
    with patch("sys.stdout", stdout_buf):
        res = run_behavior(
            behavior="structural",
            acts_dir=acts_dir,
            l8_hook=1,
            l0_hook=0,
            run_id="dryrun_id",
            mode="dryrun",
            input_file=data_path,
            runs_dir=runs_dir,
            check_documented_counts=False,
        )

    output = stdout_buf.getvalue()

    # Scan output for AUROC leaks
    assert "AUROC" not in output
    assert "auroc" not in output
    assert "select_aurocs" not in output
    assert "score_test" not in output

    # Verify no TEST_READ or test_metadata.json was written anywhere
    assert not (runs_dir / "dryrun_id" / "TEST_READ").exists()
    assert not (runs_dir / "dryrun_id" / "test_metadata.json").exists()


# ============================================================================
# R3: Final mode refusals
# ============================================================================


def test_r3_final_mode_refusal_missing_freeze_yaml(tiny_model: torch.nn.Module, tmp_path: Path):
    """MUST-FAIL: final mode refuses when FREEZE.yaml does not exist."""
    data_path = tmp_path / "data.jsonl"
    sha = make_synthetic_jsonl_dataset(data_path, "structural", n_pairs_per_split=4)
    out_dir = tmp_path / "acts"

    extract_activations(
        behavior="structural",
        hooks=[0, 4, 9, 11],
        run_id="run_f1",
        out_dir=out_dir,
        batch_size=4,
        input_file=data_path,
        model=tiny_model,
        expected_sha256=sha,
    )

    acts_dir = out_dir / "run_f1" / "structural"

    with pytest.raises(FileNotFoundError, match="FREEZE file not found"):
        run_behavior(
            behavior="structural",
            acts_dir=acts_dir,
            l8_hook=9,
            l0_hook=0,
            l4_hook=4,
            l11_hook=11,
            run_id="s1-structural-v1",
            mode="final",
            input_file=data_path,
            freeze_file=tmp_path / "nonexistent_freeze.yaml",
            check_documented_counts=False,
        )


def test_r3_final_mode_refusal_dirty_working_tree(tiny_model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """MUST-FAIL: final mode refuses when git status check indicates dirty working tree."""
    data_path = tmp_path / "data.jsonl"
    sha = make_synthetic_jsonl_dataset(data_path, "structural", n_pairs_per_split=4)
    freeze_synthetic_input(monkeypatch, "structural", sha)
    out_dir = tmp_path / "acts"

    extract_activations(
        behavior="structural",
        hooks=[0, 4, 9, 11],
        run_id="run_f2",
        out_dir=out_dir,
        batch_size=4,
        input_file=data_path,
        model=tiny_model,
    )

    acts_dir = out_dir / "run_f2" / "structural"

    freeze_yaml = tmp_path / "FREEZE.yaml"
    freeze_data = make_valid_freeze_data(freeze_id="v1", behavior="structural", sha=sha)
    with open(freeze_yaml, "w") as f:
        yaml.dump(freeze_data, f)

    # Monkeypatch git check to return dirty
    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=False):
        with pytest.raises(RuntimeError, match="Git working tree for src/ and configs/ is dirty"):
            run_behavior(
                behavior="structural",
                acts_dir=acts_dir,
                l8_hook=9,
                l0_hook=0,
                l4_hook=4,
                l11_hook=11,
                run_id="s1-structural-v1",
                mode="final",
                input_file=data_path,
                freeze_file=freeze_yaml,
                check_documented_counts=False,
            )


def test_r3_final_mode_refusal_existing_test_read(tiny_model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """MUST-FAIL: final mode refuses when runs/<run_id>/TEST_READ already exists."""
    data_path = tmp_path / "data.jsonl"
    sha = make_synthetic_jsonl_dataset(data_path, "structural", n_pairs_per_split=4)
    freeze_synthetic_input(monkeypatch, "structural", sha)
    out_dir = tmp_path / "acts"

    extract_activations(
        behavior="structural",
        hooks=[0, 4, 9, 11],
        run_id="run_f3",
        out_dir=out_dir,
        batch_size=4,
        input_file=data_path,
        model=tiny_model,
    )

    acts_dir = out_dir / "run_f3" / "structural"
    runs_dir = tmp_path / "runs"
    run_id = "s1-structural-v1"

    # Pre-create TEST_READ
    target_run_dir = runs_dir / run_id
    target_run_dir.mkdir(parents=True)
    (target_run_dir / "TEST_READ").write_text("in progress\n")

    freeze_yaml = tmp_path / "FREEZE.yaml"
    freeze_data = make_valid_freeze_data(freeze_id="v1", behavior="structural", sha=sha)
    with open(freeze_yaml, "w") as f:
        yaml.dump(freeze_data, f)

    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=True):
        with pytest.raises(FileExistsError, match="Ledger file TEST_READ already exists"):
            run_behavior(
                behavior="structural",
                acts_dir=acts_dir,
                l8_hook=9,
                l0_hook=0,
                l4_hook=4,
                l11_hook=11,
                run_id=run_id,
                mode="final",
                input_file=data_path,
                freeze_file=freeze_yaml,
                runs_dir=runs_dir,
                check_documented_counts=False,
            )


def test_r3_final_mode_refusal_manifest_freeze_mismatch(tiny_model: torch.nn.Module, tmp_path: Path):
    """MUST-FAIL: final mode refuses when manifest fields mismatch FREEZE.yaml."""
    data_path = tmp_path / "data.jsonl"
    sha = make_synthetic_jsonl_dataset(data_path, "structural", n_pairs_per_split=4)
    out_dir = tmp_path / "acts"

    extract_activations(
        behavior="structural",
        hooks=[0, 4, 9, 11],
        run_id="run_f4",
        out_dir=out_dir,
        batch_size=4,
        input_file=data_path,
        model=tiny_model,
        expected_sha256=sha,
    )

    acts_dir = out_dir / "run_f4" / "structural"

    freeze_yaml = tmp_path / "FREEZE.yaml"
    freeze_data = make_valid_freeze_data(freeze_id="v1", behavior="structural", sha=sha)
    freeze_data["model_name"] = "DifferentModel"  # Mismatch!
    with open(freeze_yaml, "w") as f:
        yaml.dump(freeze_data, f)

    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=True):
        with pytest.raises(ValueError, match="Manifest model_name"):
            run_behavior(
                behavior="structural",
                acts_dir=acts_dir,
                l8_hook=9,
                l0_hook=0,
                l4_hook=4,
                l11_hook=11,
                run_id="s1-structural-v1",
                mode="final",
                input_file=data_path,
                freeze_file=freeze_yaml,
                check_documented_counts=False,
            )


# ============================================================================
# R4: End-to-end integration: extractor -> runner final -> gap.py analyze_metadata
# ============================================================================


def test_r4_end_to_end_extractor_runner_final_gap(tiny_model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """R4: Complete integration pipeline on tiny synthetic fixtures for two behaviors:

    1. Extractor generates float32 arrays and manifest.
    2. Runner final mode runs sweeps and score_test into tmp_runs_dir.
    3. gap.py analyze_metadata reads saved test_metadata.json files and computes verdict.
    """
    runs_dir = tmp_path / "runs"
    acts_dir = tmp_path / "acts"

    # Datasets for structural and entities
    data_str = tmp_path / "structural.jsonl"
    data_ent = tmp_path / "entities.jsonl"

    sha_str = make_synthetic_jsonl_dataset(data_str, "structural", n_pairs_per_split=6, seed=42)
    freeze_synthetic_input(monkeypatch, "structural", sha_str)
    sha_ent = make_synthetic_jsonl_dataset(data_ent, "entities", n_pairs_per_split=6, seed=43)
    freeze_synthetic_input(monkeypatch, "entities", sha_ent)

    # 1. Extractor for structural and entities
    extract_activations(
        behavior="structural",
        hooks=[0, 4, 9, 11],
        run_id="run_acts_str",
        out_dir=acts_dir,
        batch_size=4,
        input_file=data_str,
        model=tiny_model,
    )
    extract_activations(
        behavior="entities",
        hooks=[0, 4, 9, 11],
        run_id="run_acts_ent",
        out_dir=acts_dir,
        batch_size=4,
        input_file=data_ent,
        model=tiny_model,
    )

    acts_dir_str = acts_dir / "run_acts_str" / "structural"
    acts_dir_ent = acts_dir / "run_acts_ent" / "entities"

    # 2. Freeze configuration
    freeze_yaml = tmp_path / "FREEZE.yaml"
    freeze_data = make_valid_freeze_data(
        freeze_id="frozen01",
        behavior=["structural", "entities"],
        sha={"structural": sha_str, "entities": sha_ent},
    )
    with open(freeze_yaml, "w") as f:
        yaml.dump(freeze_data, f)

    run_id_str = "s1-structural-frozen01"
    run_id_ent = "s1-entities-frozen01"

    # 3. Runner final mode for structural and entities
    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=True):
        res_str = run_behavior(
            behavior="structural",
            acts_dir=acts_dir_str,
            l8_hook=9,
            l0_hook=0,
            l4_hook=4,
            l11_hook=11,
            run_id=run_id_str,
            mode="final",
            input_file=data_str,
            freeze_file=freeze_yaml,
            runs_dir=runs_dir,
            check_documented_counts=False,
        )
        res_ent = run_behavior(
            behavior="entities",
            acts_dir=acts_dir_ent,
            l8_hook=9,
            l0_hook=0,
            l4_hook=4,
            l11_hook=11,
            run_id=run_id_ent,
            mode="final",
            input_file=data_ent,
            freeze_file=freeze_yaml,
            runs_dir=runs_dir,
            check_documented_counts=False,
        )

    # Verify test_metadata.json and completed TEST_READ files exist
    meta_path_str = runs_dir / run_id_str / "test_metadata.json"
    meta_path_ent = runs_dir / run_id_ent / "test_metadata.json"
    assert meta_path_str.exists()
    assert meta_path_ent.exists()
    assert "TEST_READ completed" in (runs_dir / run_id_str / "TEST_READ").read_text()
    assert "TEST_READ completed" in (runs_dir / run_id_ent / "TEST_READ").read_text()

    # 4. gap.py analyzes metadata and computes verdict
    with open(meta_path_str) as f:
        meta_dict_str = json.load(f)
    with open(meta_path_ent) as f:
        meta_dict_ent = json.load(f)

    gap_res = gap.analyze_metadata(
        metadata_by_behavior={"structural": meta_dict_str, "entities": meta_dict_ent},
        out_run_id="gap_out_test",
        B=100,
        seed=42,
    )

    assert "verdict" in gap_res
    assert "h1_status" in gap_res["verdict"]
    assert gap_res["verdict"]["h1_status"] in ("supported", "inconclusive", "not supported")
    assert "table" in gap_res
    assert any(
        phrase in gap_res["verdict"]["text"].lower()
        for phrase in ["order-dependent gain", "the gain cannot be", "no order-dependent gain", "inconclusive"]
    )


# ============================================================================
# Prompt 21 Gates: R-REG, R-P1, R-P2, R-GIT
# ============================================================================


def test_r_reg_golden_loader_and_sha256_constants():
    """Gate R-REG:

    1. Recompute load_behavior_dataset against tests/fixtures/loader_golden.json.
    2. Assert the three existing FROZEN_DATASET_SHA256 strings are unchanged.
    3. Assert sha256 of probes.py, features.py, gap.py are unchanged.
    """
    # 1. Assert three existing FROZEN_DATASET_SHA256 strings unchanged
    assert FROZEN_DATASET_SHA256["entities"] == "0b8f094db0c6e52288db67c0b6b33552e08581e1d77770e15c76a14fc5af524b"
    assert FROZEN_DATASET_SHA256["structural"] == "417363101f97dec255caadee35af9e07f65deb9c4322a0ef11fd5890b4bea4c1"
    assert FROZEN_DATASET_SHA256["langswitch"] == "ad5804e6d780ec8595ddca5140e71a03e6a73fb113179cddccdfc727da4ac083"

    # 2. Assert sha256 of probes.py, features.py, gap.py unchanged
    repo_root = Path(__file__).resolve().parents[1]
    measure_dir = repo_root / "src" / "stsae" / "measure"
    assert compute_file_sha256(measure_dir / "probes.py") == "4ef17b38031b165746471de494b0c19a79615ed4e871ad7a65d664cc092d73ff"
    assert compute_file_sha256(measure_dir / "features.py") == "5d96b380375bc1107d2163099c0a7ecd489c314fee6d0f077498a9477fa2d845"
    assert compute_file_sha256(measure_dir / "gap.py") == "b6e4a418e2dc51e064d034ee348728228d3f48b870f1eb690a1ce8f30ead12dc"

    # 3. Recompute against tests/fixtures/loader_golden.json
    def canonical_sha256(val):
        if val is None:
            return None
        if isinstance(val, np.ndarray):
            s = json.dumps(val.tolist(), separators=(",", ":"))
        elif isinstance(val, list):
            if len(val) > 0 and isinstance(val[0], set):
                s = json.dumps([sorted(list(x)) for x in val], separators=(",", ":"))
            elif len(val) > 0 and isinstance(val[0], dict):
                s = json.dumps(val, sort_keys=True, separators=(",", ":"))
            else:
                s = json.dumps(val, separators=(",", ":"))
        else:
            s = json.dumps(val, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(s.encode("utf-8")).hexdigest()

    golden_file = repo_root / "tests" / "fixtures" / "loader_golden.json"
    assert golden_file.exists(), f"Missing {golden_file}"
    with open(golden_file, "r", encoding="utf-8") as f:
        golden = json.load(f)

    field_names = ["t", "y", "split", "cluster", "pair", "record_key", "exclude", "meta"]

    # Real files if present
    real_files = {
        "entities": repo_root / "data" / "behaviors" / "multitoken_entity_v2.jsonl",
        "structural": repo_root / "data" / "behaviors" / "structural_v1.jsonl",
        "langswitch": repo_root / "data" / "behaviors" / "language_switch_v2.jsonl",
    }
    for beh, p in real_files.items():
        if p.exists():
            ret = load_behavior_dataset(beh, p, check_documented_counts=True)
            for name, val in zip(field_names, ret):
                cur = canonical_sha256(val)
                exp = golden[f"real_{beh}"][name]
                assert cur == exp, f"Mismatch in real_{beh} field '{name}'"

    # Synthetic fixtures
    for beh in ["entities", "structural", "langswitch"]:
        fix_path = repo_root / "tests" / "fixtures" / f"synthetic_{beh}.jsonl"
        assert fix_path.exists(), f"Missing fixture file {fix_path}"
        ret = load_behavior_dataset(beh, fix_path, check_documented_counts=False)
        for name, val in zip(field_names, ret):
            cur = canonical_sha256(val)
            exp = golden[f"fixture_{beh}"][name]
            assert cur == exp, f"Mismatch in fixture_{beh} field '{name}'"


def test_r_p1_persistence_fixture_fields_match_record_batch(tmp_path: Path):
    """Gate R-P1: Persistence fixture fields match RecordBatch exactly."""
    path_pers = tmp_path / "persistence.jsonl"
    make_synthetic_jsonl_dataset(path_pers, "persistence", n_pairs_per_split=4, seed=42)
    t, y, sp, cl, pr, rk, exc, meta = load_behavior_dataset("persistence", path_pers, check_documented_counts=False)

    assert len(t) == 24
    assert set(y) == {0, 1}
    assert exc is None
    assert meta is None
    assert len(set(rk)) == 24
    assert len(set(cl)) == 24  # All doc_ids are unique
    for k in rk:
        assert str(k).startswith("persistence_v3:")

    # Build RecordBatch with synthetic acts
    acts = np.zeros((24, 256, 16), dtype=np.float32)
    rb = RecordBatch(
        H=acts,
        t=t,
        y=y,
        split=sp,
        cluster=cl,
        pair=pr,
        record_key=rk,
        exclude=exc,
        meta=meta,
    )
    assert rb.n_records == 24
    assert np.array_equal(rb.t, t)
    assert np.array_equal(rb.y, y)
    assert list(rb.split) == list(sp)
    assert list(rb.cluster) == list(cl)
    assert list(rb.pair) == list(pr)
    assert list(rb.record_key) == list(rk)
    assert rb.exclude is None
    assert rb.meta is None


def test_r_p2_persistence_must_fail_cases(tmp_path: Path):
    """Gate R-P2:

    Must-fail:
    1. missing doc_id raises KeyError.
    2. duplicate doc_id raises ValueError (even with count check off).
    3. missing record_key raises KeyError.
    4. count mismatch raises ValueError with check_documented_counts=True.
    """
    # 1. Missing doc_id
    p1 = tmp_path / "missing_doc.jsonl"
    recs = [
        {"token_ids": [1] * 256, "label": True, "split": "fit", "pair_id": 1, "t": 100, "record_key": "persistence_v3:1:1"},
        {"token_ids": [1] * 256, "label": False, "split": "fit", "pair_id": 1, "t": 100, "record_key": "persistence_v3:1:0"},
    ]
    with open(p1, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    with pytest.raises(KeyError, match="missing 'doc_id'"):
        load_behavior_dataset("persistence", p1, check_documented_counts=False)

    # 2. Duplicate doc_id (even with check_documented_counts=False)
    p2 = tmp_path / "duplicate_doc.jsonl"
    recs2 = [
        {"token_ids": [1] * 256, "label": True, "split": "fit", "pair_id": 1, "doc_id": "shared_doc", "t": 100, "record_key": "persistence_v3:1:1"},
        {"token_ids": [1] * 256, "label": False, "split": "fit", "pair_id": 1, "doc_id": "shared_doc", "t": 100, "record_key": "persistence_v3:1:0"},
    ]
    with open(p2, "w") as f:
        for r in recs2:
            f.write(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="Duplicate doc_id detected"):
        load_behavior_dataset("persistence", p2, check_documented_counts=False)

    # 3. Missing record_key raises KeyError (no fallback to rec_{idx})
    p3 = tmp_path / "missing_key.jsonl"
    recs3 = [
        {"token_ids": [1] * 256, "label": True, "split": "fit", "pair_id": 1, "doc_id": "doc1", "t": 100},
        {"token_ids": [1] * 256, "label": False, "split": "fit", "pair_id": 1, "doc_id": "doc2", "t": 100},
    ]
    with open(p3, "w") as f:
        for r in recs3:
            f.write(json.dumps(r) + "\n")
    with pytest.raises(KeyError, match="missing required 'record_key'"):
        load_behavior_dataset("persistence", p3, check_documented_counts=False)

    # 4. Count mismatch raises ValueError
    p4 = tmp_path / "count_mismatch.jsonl"
    make_synthetic_jsonl_dataset(p4, "persistence", n_pairs_per_split=4, seed=42)
    with pytest.raises(ValueError, match="Count mismatch for behavior 'persistence'"):
        load_behavior_dataset("persistence", p4, check_documented_counts=True)


def test_r_git_runner_final_mode_git_fail_closed(tiny_model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Gate R-GIT (runner): git check returns False on exception, final mode refuses."""
    import subprocess

    def mock_check_output(*args, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=args[0])

    monkeypatch.setattr(subprocess, "check_output", mock_check_output)
    assert check_git_clean_src_configs() is False

    # Set up valid manifest and FREEZE so it reaches git clean check
    data_path = tmp_path / "data.jsonl"
    sha = make_synthetic_jsonl_dataset(data_path, "structural", n_pairs_per_split=4)
    freeze_synthetic_input(monkeypatch, "structural", sha)
    out_dir = tmp_path / "acts"

    extract_activations(
        behavior="structural",
        hooks=[0, 4, 9, 11],
        run_id="run_git_test",
        out_dir=out_dir,
        batch_size=4,
        input_file=data_path,
        model=tiny_model,
    )
    acts_dir = out_dir / "run_git_test" / "structural"

    freeze_yaml = tmp_path / "FREEZE.yaml"
    freeze_data = make_valid_freeze_data(freeze_id="v1", behavior="structural", sha=sha)
    with open(freeze_yaml, "w") as f:
        yaml.dump(freeze_data, f)

    # In final mode, run_behavior refuses with RuntimeError because git check failed open -> closed
    with pytest.raises(RuntimeError, match="Git working tree for src/ and configs/ is dirty"):
        run_behavior(
            behavior="structural",
            acts_dir=acts_dir,
            l8_hook=9,
            l0_hook=0,
            l4_hook=4,
            l11_hook=11,
            run_id="s1-structural-v1",
            mode="final",
            input_file=data_path,
            freeze_file=freeze_yaml,
            check_documented_counts=False,
        )


# ============================================================================
# Prompt 22 Gates: R-DROP, R-PROV, E-MAN runner, R-LAYERS
# ============================================================================


def test_r_drop_position_filter_unit_dropping(tmp_path: Path):
    """Gate R-DROP:
    - Fixture with records at p=13/14 drops WHOLE UNITS.
    - Assert kept + dropped == original.
    - Drop set is independent of labels (flip all labels, exact same drop set).
    - Structural and langswitch fixtures drop 0.
    """
    fixture_path = tmp_path / "entities_drop_test.jsonl"
    records = []
    # 8 pairs (16 records)
    for p in range(1, 9):
        # Pair 1 has record 0 with span[0] = 14 (p=14 < 15)
        # Pair 2 has record 1 with t = 13 (p=13 < 15)
        # Other pairs have span=[20, 22] and t=25 (all >= 15)
        if p == 1:
            s_pos = [14, 16]
            t_pos = 16
            s_neg = [20, 22]
            t_neg = 22
        elif p == 2:
            s_pos = [20, 22]
            t_pos = 20
            s_neg = [20, 22]
            t_neg = 13  # t < 15
        else:
            s_pos = [20, 22]
            t_pos = 25
            s_neg = [20, 22]
            t_neg = 25

        rec_pos = {
            "text": f"pair {p} pos",
            "token_ids": [10] * 256,
            "label": True,
            "split": "fit",
            "pair_id": p,
            "doc_id": f"doc_{p}_pos",
            "t": t_pos,
            "span": s_pos,
            "behavior": "entities",
        }
        rec_neg = {
            "text": f"pair {p} neg",
            "token_ids": [10] * 256,
            "label": False,
            "split": "fit",
            "pair_id": p,
            "doc_id": f"doc_{p}_neg",
            "t": t_neg,
            "span": s_neg,
            "behavior": "entities",
        }
        records.extend([rec_pos, rec_neg])

    with open(fixture_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    res = load_behavior_dataset("entities", fixture_path, check_documented_counts=False)
    # Pairs 1 and 2 (both partner records for each) must be dropped -> 4 records dropped
    assert len(res.t) == 12
    assert res.drop_stats["dropped_records"] == 4
    assert res.drop_stats["dropped_units"] == 2
    assert res.drop_stats["kept_records"] + res.drop_stats["dropped_records"] == 16
    kept_pairs = set(res.pair)
    assert "pair_1" not in kept_pairs
    assert "pair_2" not in kept_pairs
    for p in range(3, 9):
        assert f"pair_{p}" in kept_pairs

    # Label independence test: flip all labels
    fixture_flipped = tmp_path / "entities_flipped.jsonl"
    with open(fixture_flipped, "w", encoding="utf-8") as f:
        for r in records:
            r_flip = dict(r)
            r_flip["label"] = not r_flip["label"]
            f.write(json.dumps(r_flip) + "\n")

    res_flipped = load_behavior_dataset("entities", fixture_flipped, check_documented_counts=False)
    assert np.array_equal(res.kept_indices, res_flipped.kept_indices)
    assert res.drop_stats["dropped_records"] == res_flipped.drop_stats["dropped_records"]
    assert res.drop_stats["dropped_units"] == res_flipped.drop_stats["dropped_units"]

    # Structural and langswitch fixtures drop 0
    repo_root = Path(__file__).resolve().parents[1]
    synth_str = repo_root / "tests" / "fixtures" / "synthetic_structural.jsonl"
    synth_ls = repo_root / "tests" / "fixtures" / "synthetic_langswitch.jsonl"
    res_str = load_behavior_dataset("structural", synth_str, check_documented_counts=False)
    res_ls = load_behavior_dataset("langswitch", synth_ls, check_documented_counts=False)
    assert res_str.drop_stats["dropped_records"] == 0
    assert res_str.drop_stats["dropped_units"] == 0
    assert res_ls.drop_stats["dropped_records"] == 0
    assert res_ls.drop_stats["dropped_units"] == 0


def test_r_prov_metrics_provenance_and_freeze_mismatch(tiny_model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Gate R-PROV:
    - metrics.json written with provenance in final mode.
    - Mismatch between manifest and FREEZE refuses.
    """
    data_path = tmp_path / "data.jsonl"
    sha = make_synthetic_jsonl_dataset(data_path, "structural", n_pairs_per_split=6)
    freeze_synthetic_input(monkeypatch, "structural", sha)
    out_dir = tmp_path / "acts"
    runs_dir = tmp_path / "runs"

    extract_activations(
        behavior="structural",
        hooks=[0, 4, 9, 11],
        run_id="run_prov_test",
        out_dir=out_dir,
        batch_size=4,
        input_file=data_path,
        model=tiny_model,
    )
    acts_dir = out_dir / "run_prov_test" / "structural"

    # Valid run writes metrics.json with provenance
    run_id = "s1-structural-v1"
    freeze_yaml = tmp_path / "FREEZE.yaml"
    freeze_data = make_valid_freeze_data(freeze_id="v1", behavior="structural", sha=sha)
    with open(freeze_yaml, "w") as f:
        yaml.dump(freeze_data, f)

    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=True):
        res = run_behavior(
            behavior="structural",
            acts_dir=acts_dir,
            l8_hook=9,
            l0_hook=0,
            l4_hook=4,
            l11_hook=11,
            run_id=run_id,
            mode="final",
            input_file=data_path,
            freeze_file=freeze_yaml,
            runs_dir=runs_dir,
            check_documented_counts=False,
        )

    metrics_path = runs_dir / run_id / "metrics.json"
    assert metrics_path.exists()
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert metrics["run_id"] == run_id
    assert metrics["model_repo"] == "EleutherAI/pythia-160m"
    assert metrics["model_commit_sha"] == "random-init-test"
    assert "tokenizer" in metrics
    assert "dataset_provenance" in metrics
    assert "freeze_provenance" in metrics
    assert "position_filter_stats" in metrics

    # Defect 1: model_commit_sha mismatch between manifest and FREEZE refuses
    run_id_mismatch = "s1-structural-v2"
    freeze_yaml_bad_commit = tmp_path / "FREEZE_bad_commit.yaml"
    freeze_bad_commit = make_valid_freeze_data(freeze_id="v2", behavior="structural", sha=sha)
    freeze_bad_commit["model_commit_sha"] = "0000000000000000000000000000000000000000"
    with open(freeze_yaml_bad_commit, "w") as f:
        yaml.dump(freeze_bad_commit, f)

    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=True):
        with pytest.raises(ValueError, match="model_commit_sha"):
            run_behavior(
                behavior="structural",
                acts_dir=acts_dir,
                l8_hook=9,
                l0_hook=0,
                l4_hook=4,
                l11_hook=11,
                run_id=run_id_mismatch,
                mode="final",
                input_file=data_path,
                freeze_file=freeze_yaml_bad_commit,
                runs_dir=runs_dir,
                check_documented_counts=False,
            )

    # Defect 2: dataset_provenance mismatch between manifest and FREEZE refuses
    run_id_bad_prov = "s1-structural-v3"
    freeze_yaml_bad_prov = tmp_path / "FREEZE_bad_prov.yaml"
    freeze_bad_prov = make_valid_freeze_data(freeze_id="v3", behavior="structural", sha=sha)
    freeze_bad_prov["dataset_provenance"]["structural"]["split"] = "mismatch_split"
    with open(freeze_yaml_bad_prov, "w") as f:
        yaml.dump(freeze_bad_prov, f)

    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=True):
        with pytest.raises(ValueError, match="dataset_provenance"):
            run_behavior(
                behavior="structural",
                acts_dir=acts_dir,
                l8_hook=9,
                l0_hook=0,
                l4_hook=4,
                l11_hook=11,
                run_id=run_id_bad_prov,
                mode="final",
                input_file=data_path,
                freeze_file=freeze_yaml_bad_prov,
                runs_dir=runs_dir,
                check_documented_counts=False,
            )


def test_e_man_runner_final_mode_refuses_unknown_provenance(tiny_model: torch.nn.Module, tmp_path: Path):
    """Gate E-MAN: Runner's final mode refuses any 'UNKNOWN' in manifest provenance."""
    data_path = tmp_path / "data.jsonl"
    sha = make_synthetic_jsonl_dataset(data_path, "structural", n_pairs_per_split=6)
    out_dir = tmp_path / "acts"
    runs_dir = tmp_path / "runs"

    extract_activations(
        behavior="structural",
        hooks=[0, 4, 9, 11],
        run_id="run_unknown_prov",
        out_dir=out_dir,
        batch_size=4,
        input_file=data_path,
        model=tiny_model,
        expected_sha256=sha,
    )
    acts_dir = out_dir / "run_unknown_prov" / "structural"

    # Inject UNKNOWN into manifest's provenance
    manifest_path = acts_dir / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest["dataset_provenance"]["source_repo"] = "UNKNOWN"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    freeze_yaml = tmp_path / "FREEZE.yaml"
    freeze_data = make_valid_freeze_data(freeze_id="v1", behavior="structural", sha=sha)
    freeze_data["dataset_provenance"]["structural"]["source_repo"] = "UNKNOWN"
    with open(freeze_yaml, "w") as f:
        yaml.dump(freeze_data, f)

    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=True):
        with pytest.raises(ValueError, match="UNKNOWN"):
            run_behavior(
                behavior="structural",
                acts_dir=acts_dir,
                l8_hook=9,
                l0_hook=0,
                l4_hook=4,
                l11_hook=11,
                run_id="s1-structural-v1",
                mode="final",
                input_file=data_path,
                freeze_file=freeze_yaml,
                runs_dir=runs_dir,
                check_documented_counts=False,
            )


def test_r_layers_descriptive_sweeps_and_byte_identical_verdict(tiny_model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Gate R-LAYERS:
    - A fixture run with 4 hooks writes one TEST_READ and a test_metadata.json containing all four sweeps.
    - A second final run is refused.
    - Verdict output for structural/entities is byte-identical whether or not L4/L11 are present in sweeps.
    """
    runs_dir = tmp_path / "runs"
    acts_dir = tmp_path / "acts"

    data_str = tmp_path / "structural.jsonl"
    data_ent = tmp_path / "entities.jsonl"
    sha_str = make_synthetic_jsonl_dataset(data_str, "structural", n_pairs_per_split=6, seed=42)
    freeze_synthetic_input(monkeypatch, "structural", sha_str)
    sha_ent = make_synthetic_jsonl_dataset(data_ent, "entities", n_pairs_per_split=6, seed=43)
    freeze_synthetic_input(monkeypatch, "entities", sha_ent)

    extract_activations(
        behavior="structural",
        hooks=[0, 4, 9, 11],
        run_id="run_rlayers_str",
        out_dir=acts_dir,
        batch_size=4,
        input_file=data_str,
        model=tiny_model,
    )
    extract_activations(
        behavior="entities",
        hooks=[0, 4, 9, 11],
        run_id="run_rlayers_ent",
        out_dir=acts_dir,
        batch_size=4,
        input_file=data_ent,
        model=tiny_model,
    )

    acts_dir_str = acts_dir / "run_rlayers_str" / "structural"
    acts_dir_ent = acts_dir / "run_rlayers_ent" / "entities"

    freeze_yaml = tmp_path / "FREEZE.yaml"
    freeze_data = make_valid_freeze_data(
        freeze_id="v_layers",
        behavior=["structural", "entities"],
        sha={"structural": sha_str, "entities": sha_ent},
    )
    with open(freeze_yaml, "w") as f:
        yaml.dump(freeze_data, f)

    run_id_str = "s1-structural-v_layers"
    run_id_ent = "s1-entities-v_layers"

    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=True):
        res_str = run_behavior(
            behavior="structural",
            acts_dir=acts_dir_str,
            l8_hook=9,
            l0_hook=0,
            l4_hook=4,
            l11_hook=11,
            run_id=run_id_str,
            mode="final",
            input_file=data_str,
            freeze_file=freeze_yaml,
            runs_dir=runs_dir,
            check_documented_counts=False,
        )
        res_ent = run_behavior(
            behavior="entities",
            acts_dir=acts_dir_ent,
            l8_hook=9,
            l0_hook=0,
            l4_hook=4,
            l11_hook=11,
            run_id=run_id_ent,
            mode="final",
            input_file=data_ent,
            freeze_file=freeze_yaml,
            runs_dir=runs_dir,
            check_documented_counts=False,
        )

    # 1. Check test_metadata.json contains all four sweeps
    meta_path_str = runs_dir / run_id_str / "test_metadata.json"
    with open(meta_path_str, "r", encoding="utf-8") as f:
        meta_str = json.load(f)
    assert set(meta_str["aurocs"].keys()) == {"L8", "L0", "L4", "L11"}

    # 2. Check exactly one TEST_READ per behavior
    assert "TEST_READ completed" in (runs_dir / run_id_str / "TEST_READ").read_text()
    assert "TEST_READ completed" in (runs_dir / run_id_ent / "TEST_READ").read_text()

    # 3. Second final run refused
    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=True):
        with pytest.raises(FileExistsError, match="TEST_READ already exists"):
            run_behavior(
                behavior="structural",
                acts_dir=acts_dir_str,
                l8_hook=9,
                l0_hook=0,
                l4_hook=4,
                l11_hook=11,
                run_id=run_id_str,
                mode="final",
                input_file=data_str,
                freeze_file=freeze_yaml,
                runs_dir=runs_dir,
                check_documented_counts=False,
            )

    # 4. Byte-identical verdict check: with L4/L11 vs without L4/L11
    meta_path_ent = runs_dir / run_id_ent / "test_metadata.json"
    with open(meta_path_ent, "r", encoding="utf-8") as f:
        meta_ent = json.load(f)

    # Run gap with all 4 sweeps
    gap_res_4l = gap.analyze_metadata(
        metadata_by_behavior={"structural": meta_str, "entities": meta_ent},
        out_run_id="gap_full_4layers",
        B=100,
        seed=42,
    )

    # Create 2-layer copies (L8 and L0 only)
    meta_str_2l = json.loads(json.dumps(meta_str))
    meta_ent_2l = json.loads(json.dumps(meta_ent))
    sweep_keys = [
        "tau_star",
        "chosen_C",
        "probe_type",
        "confirmatory",
        "converged",
        "n_iter",
        "single_class_fold_count",
        "c_at_edge",
        "scores",
        "aurocs",
        "select_aurocs_by_tau",
        "select_aurocs",
    ]
    for k in sweep_keys:
        if k in meta_str_2l:
            meta_str_2l[k] = {s: meta_str_2l[k][s] for s in ("L8", "L0") if s in meta_str_2l[k]}
        if k in meta_ent_2l:
            meta_ent_2l[k] = {s: meta_ent_2l[k][s] for s in ("L8", "L0") if s in meta_ent_2l[k]}

    gap_res_2l = gap.analyze_metadata(
        metadata_by_behavior={"structural": meta_str_2l, "entities": meta_ent_2l},
        out_run_id="gap_2layers_only",
        B=100,
        seed=42,
    )

    # Verdict must be identical
    assert gap_res_4l["verdict"] == gap_res_2l["verdict"]

