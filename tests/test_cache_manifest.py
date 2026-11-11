"""The activation-cache manifest is the #3 gate: a truncated or corrupted shard
is refused by name from ``manifest.json``, never by a confusing loader error,
and the cache's mean activation norm is checked against the fixture's."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from stsae.data.activations import MANIFEST, CacheMeta, build_manifest, shard_path, verify_cache


@pytest.fixture
def cache(tmp_path, tiny_acts):
    """Two shards cut from the fixture, plus a fixture file that claims the same model/layer."""
    root = tmp_path / "acts"
    root.mkdir()
    acts = tiny_acts.to(torch.bfloat16)
    save_file({"acts": acts[:32]}, str(shard_path(root, 0)))
    save_file({"acts": acts[32:]}, str(shard_path(root, 1)))
    CacheMeta(model_name="m", layer=8, window_len=acts.shape[1], d_model=acts.shape[2],
              n_windows=acts.shape[0], n_shards=2, model_revision="abc").save(root)
    fixture = tmp_path / "fx.npz"
    w, length = acts.shape[:2]
    np.savez(fixture, acts=tiny_acts.numpy().astype(np.float16), token_ids=np.zeros((w, length), np.int32),
             doc_id=np.zeros((w, length), np.int32), version=np.array(2), model=np.array("m"),
             layer=np.array(8), eos_id=np.array(0), seed=np.array(0))
    return root, fixture


def test_manifest_round_trip(cache, capsys):
    """Known answer: a complete cache builds a manifest and verifies, norm within 5%."""
    root, fixture = cache
    manifest = build_manifest(root)
    assert set(manifest["shards"]) == {"shard_00000.safetensors", "shard_00001.safetensors"}
    assert manifest["model_revision"] == "abc"
    assert json.loads((root / MANIFEST).read_text()) == manifest
    verify_cache(root, fixture=fixture)
    assert "ok    mean norm within" in capsys.readouterr().out


def test_truncated_and_corrupted_shards_are_named(cache):
    """Must fail: truncation is caught by size, same-size corruption by sha256 --
    both name the shard, and neither is a safetensors parse error."""
    root, fixture = cache
    build_manifest(root)
    p = shard_path(root, 1)
    data = p.read_bytes()
    p.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match=r"shard_00001.*truncated"):
        verify_cache(root, fixture=fixture)
    p.write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match=r"shard_00001.*sha256"):
        verify_cache(root, fixture=fixture)


def test_incomplete_cache_has_no_manifest(cache):
    """Must fail: a cache whose array did not finish cannot be manifested."""
    root, _ = cache
    shard_path(root, 1).unlink()
    with pytest.raises(FileNotFoundError, match="1/2 shards missing"):
        build_manifest(root)


def test_norm_off_by_more_than_5pct_fails(cache):
    """Must fail: a cache from the wrong layer (norms 2x) does not pass the norm check."""
    root, fixture = cache
    for i in range(2):
        save_file({"acts": 2 * load_file(str(shard_path(root, i)))["acts"]}, str(shard_path(root, i)))
    build_manifest(root)
    with pytest.raises(ValueError, match="> 5%"):
        verify_cache(root, fixture=fixture)
