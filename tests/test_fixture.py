"""The committed fixture is the Stage 1 / Stage 2 contract (#1): activations
*plus* the token ids that produced them and a per-token document index."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from stsae.data.activations import load_fixture
from stsae.data.windows import doc_ids, pack_windows

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "tiny_acts.npz"


def _make_fixture_module():
    spec = importlib.util.spec_from_file_location("make_fixture", REPO / "scripts" / "make_fixture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shapes_and_version(tiny_batch):
    w, length, _ = tiny_batch["acts"].shape
    assert tiny_batch["token_ids"].shape == (w, length)
    assert tiny_batch["doc_id"].shape == (w, length)
    assert tiny_batch["version"] >= 2


def test_token_ids_reproduce_acts(tiny_batch):
    """Known answer: the recorded ids and seed regenerate the recorded activations."""
    mf = _make_fixture_module()
    w, length, d = tiny_batch["acts"].shape
    seed = tiny_batch["seed"]

    if tiny_batch["model"] == "synthetic":
        acts = mf.synthetic(w, length, d, seed).astype(np.float16)
        ids = mf.synthetic_token_ids(w, length, seed)
        assert np.array_equal(acts.astype(np.float32), tiny_batch["acts"].numpy())
        assert np.array_equal(ids, tiny_batch["token_ids"].numpy())
        return

    transformers = pytest.importorskip("transformers")
    lm = transformers.AutoModelForCausalLM.from_pretrained(
        tiny_batch["model"], torch_dtype=torch.float32
    ).eval()
    with torch.no_grad():
        hs = lm(tiny_batch["token_ids"][:1], output_hidden_states=True).hidden_states[tiny_batch["layer"]]
    torch.testing.assert_close(hs[0], tiny_batch["acts"][0], atol=2e-2, rtol=0)


def test_doc_id_follows_the_eos_boundaries(tiny_batch):
    expected = doc_ids(tiny_batch["token_ids"].numpy(), tiny_batch["eos_id"])
    assert np.array_equal(expected, tiny_batch["doc_id"].numpy())

    flat = tiny_batch["doc_id"].reshape(-1)
    assert flat[0] == 0
    assert torch.all(flat[1:] - flat[:-1] >= 0), "doc_id must be non-decreasing over the packed stream"
    assert flat[-1] > 0, "fixture must span more than one document, or Stage 1 cannot split by document"


def test_doc_ids_counts_eos_as_part_of_its_own_document():
    # known answer: "a b <eos> c" -> docs 0 0 0 1
    ids = np.array([[7, 8, 0, 9]], dtype=np.int32)
    assert doc_ids(ids, 0).tolist() == [[0, 0, 0, 1]]


def test_pack_windows_keeps_document_boundaries_and_drops_partial_window():
    windows = list(pack_windows(iter([[1, 2, 3, 4], [5, 6, 7]]), 3, eos_id=0))
    assert [window.tolist() for window in windows] == [[1, 2, 3], [4, 0, 5], [6, 7, 0]]
    assert [window.tolist() for window in pack_windows(iter([[1, 2, 3]]), 3, 0)] == [[1, 2, 3]]
    with pytest.raises(ValueError, match="window_len must be positive"):
        list(pack_windows(iter([[1]]), 0, eos_id=0))


def test_fixture_without_token_ids_raises(tmp_path):
    """Must fail: the old single-key fixture is an error, never a silent skip."""
    stale = tmp_path / "stale.npz"
    np.savez_compressed(stale, acts=np.zeros((2, 4, 8), dtype=np.float16))
    with pytest.raises(KeyError, match="token_ids"):
        load_fixture(stale)
