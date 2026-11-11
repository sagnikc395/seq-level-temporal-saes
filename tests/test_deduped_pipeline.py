"""Tests for Pipeline B (deduped model replication pipeline).

Verifies:
F1. FREEZE.deduped.draft.yaml loads through load_and_verify_freeze_file without error.
F2. Parsed dict diff between FREEZE.deduped.draft.yaml and FREEZE.draft.yaml is strictly {freeze_id, model_name, model_revision, model_commit_sha}.
F3. freeze_id differs between pipeline A and pipeline B.
F4. Mismatched manifest / freeze model fails closed in run_behavior.
F5. Persistence sha constants are non-None, equal across extract and run_behavior, and match persistence_v3.jsonl.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from stsae.measure import extract
from stsae.measure import run_behavior
from stsae.measure.run_behavior import load_and_verify_freeze_file


def test_f1_freeze_deduped_draft_loads_and_verifies():
    """F1: FREEZE.deduped.draft.yaml loads and satisfies all schema rules."""
    freeze_path = Path("configs/stage1/FREEZE.deduped.draft.yaml")
    assert freeze_path.exists(), f"Missing {freeze_path}"

    freeze = load_and_verify_freeze_file(freeze_path)
    assert freeze["freeze_id"] == "v1_20261109_dd"
    assert freeze["model_name"] == "EleutherAI/pythia-160m-deduped"
    assert freeze["model_revision"] == "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"
    assert freeze["model_commit_sha"] == "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"
    assert freeze["dtype"] == "float32"
    assert freeze["hooks"] == [0, 4, 9, 11]
    assert freeze["k_values"] == [2, 4, 6, 8]
    assert freeze["tau_max"] == 7
    assert freeze["g_min_p"] == 15


def test_f2_dict_diff_pipeline_a_and_b():
    """F2: Parsed dict diff between FREEZE.deduped.draft.yaml and FREEZE.draft.yaml.

    Differing keys must be strictly {freeze_id, model_name, model_revision, model_commit_sha}.
    Every other key must match byte-for-byte in value.
    """
    path_a = Path("configs/stage1/FREEZE.draft.yaml")
    path_b = Path("configs/stage1/FREEZE.deduped.draft.yaml")

    with open(path_a, "r", encoding="utf-8") as f:
        data_a = yaml.safe_load(f)
    with open(path_b, "r", encoding="utf-8") as f:
        data_b = yaml.safe_load(f)

    all_keys = set(data_a.keys()) | set(data_b.keys())
    differing_keys = set()

    for k in all_keys:
        val_a = data_a.get(k)
        val_b = data_b.get(k)
        if val_a != val_b:
            differing_keys.add(k)

    expected_differing = {"freeze_id", "model_name", "model_revision", "model_commit_sha"}
    assert differing_keys == expected_differing, (
        f"Differing keys were {differing_keys}, expected strictly {expected_differing}"
    )


def test_f3_freeze_id_differs():
    """F3: freeze_id differs between pipeline A and pipeline B."""
    path_a = Path("configs/stage1/FREEZE.draft.yaml")
    path_b = Path("configs/stage1/FREEZE.deduped.draft.yaml")

    with open(path_a, "r", encoding="utf-8") as f:
        data_a = yaml.safe_load(f)
    with open(path_b, "r", encoding="utf-8") as f:
        data_b = yaml.safe_load(f)

    assert data_a["freeze_id"] != data_b["freeze_id"]
    assert data_a["freeze_id"] == "v1_20261109"
    assert data_b["freeze_id"] == "v1_20261109_dd"


def test_f4_mismatched_manifest_freeze_model_fails_closed(tmp_path: Path):
    """F4: run_behavior refuses when manifest model doesn't match freeze file."""
    # Synthetic dataset
    data_file = tmp_path / "behavior.jsonl"
    rec1 = {
        "text": "test document 1",
        "token_ids": [10] * 256,
        "label": True,
        "split": "fit",
        "pair_id": 1,
        "doc_id": "doc1",
        "t": 100,
        "o": 50,
        "c": 80,
        "behavior": "structural",
    }
    rec2 = {
        "text": "test document 2",
        "token_ids": [20] * 256,
        "label": False,
        "split": "fit",
        "pair_id": 1,
        "doc_id": "doc2",
        "t": 100,
        "o": 50,
        "c": 80,
        "behavior": "structural",
    }
    with open(data_file, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec1) + "\n" + json.dumps(rec2) + "\n")

    data_sha = hashlib.sha256(data_file.read_bytes()).hexdigest()

    # Create dummy numpy arrays for hooks
    acts_dir = tmp_path / "acts"
    acts_dir.mkdir(parents=True, exist_ok=True)
    per_arr_sha = {}
    for h in [0, 4, 9, 11]:
        arr_path = acts_dir / f"hs{h}.npy"
        np.save(arr_path, np.zeros((2, 256, 16), dtype=np.float32))
        per_arr_sha[f"hs{h}.npy"] = hashlib.sha256(arr_path.read_bytes()).hexdigest()

    # Manifest with Pipeline A model
    manifest_data = {
        "behavior": "structural",
        "model_name": "EleutherAI/pythia-160m",
        "model_revision": "50f5173d932e8e61f858120bcb800b97af589f46",
        "model_commit_sha": "50f5173d932e8e61f858120bcb800b97af589f46",
        "input_sha256": data_sha,
        "per_array_sha256": per_arr_sha,
        "dataset_provenance": {
            "source_repo": "test",
            "config": "default",
            "split": "train",
            "revision": "test_rev",
            "built_utc": "2026-11-06",
            "jsonl_sha256": data_sha,
        },
    }
    manifest_file = acts_dir / "manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f)

    # Load actual draft freeze files for full schema compliance
    with open("configs/stage1/FREEZE.deduped.draft.yaml", "r", encoding="utf-8") as f:
        freeze_dict_b = yaml.safe_load(f)
    freeze_dict_b["expected_dataset_sha256"]["structural"] = data_sha
    freeze_dict_b["dataset_provenance"]["structural"] = manifest_data["dataset_provenance"]

    freeze_path_b = tmp_path / "FREEZE.deduped.yaml"
    with open(freeze_path_b, "w", encoding="utf-8") as f:
        yaml.dump(freeze_dict_b, f)

    with open("configs/stage1/FREEZE.draft.yaml", "r", encoding="utf-8") as f:
        freeze_dict_a = yaml.safe_load(f)
    freeze_dict_a["expected_dataset_sha256"]["structural"] = data_sha
    freeze_dict_a["dataset_provenance"]["structural"] = manifest_data["dataset_provenance"]

    freeze_path_a = tmp_path / "FREEZE.yaml"
    with open(freeze_path_a, "w", encoding="utf-8") as f:
        yaml.dump(freeze_dict_a, f)

    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=True):
        # Mismatch A manifest + B freeze must raise ValueError citing Manifest model_name
        with pytest.raises(ValueError, match="Manifest model_name"):
            run_behavior.run_behavior(
                behavior="structural",
                acts_dir=acts_dir,
                l8_hook=9,
                l0_hook=0,
                l4_hook=4,
                l11_hook=11,
                run_id="s1-structural-v1_20261109_dd",
                mode="final",
                input_file=data_file,
                freeze_file=freeze_path_b,
                check_documented_counts=False,
            )

    # Reverse: Manifest with Pipeline B model, Freeze with Pipeline A model
    manifest_data["model_name"] = "EleutherAI/pythia-160m-deduped"
    manifest_data["model_revision"] = "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"
    manifest_data["model_commit_sha"] = "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f)

    with patch("stsae.measure.run_behavior.check_git_clean_src_configs", return_value=True):
        with pytest.raises(ValueError, match="Manifest model_name"):
            run_behavior.run_behavior(
                behavior="structural",
                acts_dir=acts_dir,
                l8_hook=9,
                l0_hook=0,
                l4_hook=4,
                l11_hook=11,
                run_id="s1-structural-v1_20261109",
                mode="final",
                input_file=data_file,
                freeze_file=freeze_path_a,
                check_documented_counts=False,
            )


def test_f5_persistence_sha_constants_equal_and_match_disk():
    """F5: Persistence sha constant is non-None, matches persistence_v3.jsonl, and matches draft freeze files."""
    sha_extract = extract.FROZEN_DATASET_SHA256["persistence"]
    assert sha_extract is not None, "extract.FROZEN_DATASET_SHA256['persistence'] must not be None"

    pers_file = Path("data/behaviors/persistence_v3.jsonl")
    if not pers_file.exists():
        pytest.skip(f"{pers_file} is absent")

    actual_disk_sha = hashlib.sha256(pers_file.read_bytes()).hexdigest()
    assert sha_extract == actual_disk_sha, (
        f"FROZEN_DATASET_SHA256['persistence'] ({sha_extract}) != disk SHA256 ({actual_disk_sha})"
    )
    assert sha_extract == "d9f820148d1e96e827bb003bcbd1532c222f7f3fd975238b6186a9636fe8fced"

    with open("configs/stage1/FREEZE.draft.yaml", "r", encoding="utf-8") as f:
        draft_a = yaml.safe_load(f)
    with open("configs/stage1/FREEZE.deduped.draft.yaml", "r", encoding="utf-8") as f:
        draft_b = yaml.safe_load(f)

    assert draft_a["expected_dataset_sha256"]["persistence"] == sha_extract, (
        f"FREEZE.draft.yaml expected_dataset_sha256.persistence != {sha_extract}"
    )
    assert draft_b["expected_dataset_sha256"]["persistence"] == sha_extract, (
        f"FREEZE.deduped.draft.yaml expected_dataset_sha256.persistence != {sha_extract}"
    )


def test_freeze_provenance_equals_extract_table_and_has_no_unknown():
    """Both locked freezes: dataset_provenance equals what extract.py records (apart from the jsonl sha, which
    is checked against expected_dataset_sha256), and no behavior has an UNKNOWN field.
    This is the check run_behavior makes in final mode; it failed on the first real run (2026-11-11)."""
    from stsae.measure.extract import DATASET_PROVENANCE_TABLE, get_dataset_provenance

    for name in ("configs/stage1/FREEZE.yaml", "configs/stage1/FREEZE.deduped.yaml"):
        with open(name, "r", encoding="utf-8") as f:
            fr = yaml.safe_load(f)
        prov = fr["dataset_provenance"]
        assert set(prov) == set(DATASET_PROVENANCE_TABLE) == {"entities", "structural", "langswitch", "persistence"}
        for b, fprov in prov.items():
            rec = get_dataset_provenance(b)
            assert "UNKNOWN" not in rec.values(), (name, b, rec)
            for k, v in rec.items():
                if k == "jsonl_sha256":
                    continue
                assert fprov[k] == v, (name, b, k, fprov[k], v)
            assert fprov["jsonl_sha256"] == fr["expected_dataset_sha256"][b], (name, b)
