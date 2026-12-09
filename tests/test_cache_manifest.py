"""The activation-cache manifest is the #3 and #45 gate: a truncated or corrupted
shard is refused by name from ``manifest.json``, never by a confusing loader
error; the dataset and model the cache was built from are pinned to commit shas
in it and refused when they are missing or moving; a run config that pins a
different revision than the cache's is refused at load; and the cache's mean
activation norm is checked against the fixture's."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from stsae.data.activations import (
    MANIFEST,
    PROVENANCE_FIELDS,
    CacheMeta,
    build_loader,
    build_manifest,
    cache_activations,
    check_provenance,
    shard_path,
    verify_cache,
)

MODEL_SHA = "a" * 40
DATASET_SHA = "b" * 40


@pytest.fixture
def cache(tmp_path, tiny_acts):
    """Two shards cut from the fixture, plus a fixture file that claims the same model/layer."""
    root = tmp_path / "acts"
    root.mkdir()
    acts = tiny_acts.to(torch.bfloat16)
    save_file({"acts": acts[:32]}, str(shard_path(root, 0)))
    save_file({"acts": acts[32:]}, str(shard_path(root, 1)))
    CacheMeta(model_name="m", layer=8, window_len=acts.shape[1], d_model=acts.shape[2],
              n_windows=acts.shape[0], n_shards=2, model_revision=MODEL_SHA,
              dataset="d", dataset_config="default", dataset_revision=DATASET_SHA,
              split="train").save(root)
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
    assert manifest["model_revision"] == MODEL_SHA
    assert json.loads((root / MANIFEST).read_text()) == manifest
    verify_cache(root, fixture=fixture, resolve=False)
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
        verify_cache(root, fixture=fixture, resolve=False)
    p.write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match=r"shard_00001.*sha256"):
        verify_cache(root, fixture=fixture, resolve=False)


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
        verify_cache(root, fixture=fixture, resolve=False)


# ------------------------------------------------------- provenance (#45)


def test_manifest_pins_every_provenance_field(cache, capsys):
    """Known answer: the manifest names the dataset repo, config, revision and
    split plus the model repo and revision, and both revisions are commit shas."""
    root, _ = cache
    manifest = build_manifest(root)
    assert {k: manifest[k] for k in PROVENANCE_FIELDS} == {
        "model_name": "m", "model_revision": MODEL_SHA,
        "dataset": "d", "dataset_config": "default", "dataset_revision": DATASET_SHA,
        "split": "train",
    }
    check_provenance(manifest, resolve=False)
    assert "ok    provenance m@aaaaaaaa" in capsys.readouterr().out


@pytest.mark.parametrize("field, value, match", [
    ("dataset_revision", "main", "moving revision"),
    ("model_revision", "v1.0", "moving revision"),
    ("dataset", "", "incomplete"),
    ("dataset_config", "", "incomplete"),
    ("split", "", "incomplete"),
])
def test_unpinned_or_moving_provenance_is_refused(cache, field, value, match):
    """Must fail: a branch name records nothing (it points somewhere else
    tomorrow), and a cache from before the pin cannot be compared at all."""
    root, fixture = cache
    manifest = build_manifest(root)
    manifest[field] = value
    (root / MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=match):
        verify_cache(root, fixture=fixture, resolve=False)


def _cfg(root, **pin):
    return {"data": {"kind": "cached", "root": str(root), "batch_size": 2, "shuffle_buffer": 2,
                     "scale_c": 1.0, "drop_sink": True, "pin": pin}}


def test_a_matching_pin_loads(cache):
    """Known answer: the revisions the config pins are the cache's, so the
    loader opens it and carries the provenance on for metrics.json."""
    root, _ = cache
    loader = build_loader(_cfg(root, model_revision=MODEL_SHA, dataset_revision=DATASET_SHA),
                          device="cpu")
    assert loader.provenance["model_revision"] == MODEL_SHA
    assert loader.provenance["dataset_revision"] == DATASET_SHA


def test_a_cache_from_another_revision_is_refused_at_load(cache):
    """Must fail (the #45 gate): a cache built from a different revision than the
    config names never loads, and the message names both values."""
    root, _ = cache
    other = "c" * 40
    with pytest.raises(ValueError, match=r"provenance mismatch") as exc:
        build_loader(_cfg(root, model_revision=MODEL_SHA, dataset_revision=other), device="cpu")
    assert other in str(exc.value) and DATASET_SHA in str(exc.value)


def test_no_pin_loads_any_cache(cache):
    """A run that pins nothing is unchanged by #45: the assertion only compares
    the fields the config actually names."""
    root, _ = cache
    assert build_loader(_cfg(root), device="cpu").provenance["model_name"] == "m"


def test_cached_loader_checks_configured_layer(cache):
    root, _ = cache
    cfg = _cfg(root)
    cfg["data"]["layer"] = 8
    assert build_loader(cfg, device="cpu").meta.layer == 8
    cfg["data"]["layer"] = 9
    with pytest.raises(ValueError, match="differs from the cache layer 8"):
        build_loader(cfg, device="cpu")


def test_local_cache_uses_staged_text_and_rejects_short_input(tmp_path, monkeypatch):
    class Tokenizer:
        eos_token_id = 0

        def __call__(self, text, *, add_special_tokens):
            return {"input_ids": [int(token) for token in text.split()]}

    class Model(torch.nn.Module):
        config = SimpleNamespace(hidden_size=1)

        def forward(self, ids, *, output_hidden_states):
            activations = ids.float().unsqueeze(-1)
            return SimpleNamespace(hidden_states=[None] * 9 + [activations])

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: Tokenizer()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: Model()),
    ))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=None))
    text = tmp_path / "train.jsonl"
    text.write_text('{"text": "1 2 3 4 5 6 7"}\n')
    kwargs = dict(model_name="m", layer=9, window_len=4, device="cpu",
                  model_revision=MODEL_SHA, dataset_revision=DATASET_SHA, text_path=str(text))

    root = tmp_path / "acts"
    meta = cache_activations(root=root, n_tokens=8, **kwargs)
    assert meta.dataset_revision == DATASET_SHA and meta.dataset_config == "local-jsonl"
    assert load_file(str(shard_path(root, 0)))["acts"].squeeze(-1).tolist() == [[1, 2, 3, 4], [5, 6, 7, 0]]
    assert meta.scale == pytest.approx(6 / 22)

    short = tmp_path / "short"
    with pytest.raises(ValueError, match="too little text"):
        cache_activations(root=short, n_tokens=12, **kwargs)
    assert not (short / "meta.json").exists()
