"""Tests for shared positions helper (spec #41, Gates P1–P3)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stsae.data.activations import FIXTURE_SCALE_C, TensorLoader
from stsae.data.behaviors import filter_spans_in_G
from stsae.positions import (
    burn_in_mask,
    in_G,
    index_to_position,
    position_to_index,
)
from stsae.steer.inject import InjectionSpec, injection_hook
from stsae.steer.sweep import sweep_alpha


def test_p1_known_answers():
    """Gate P1: Known-answer tests for in_G, index/position conversion, and burn_in_mask."""
    # in_G known answers
    assert in_G(15) is True
    assert in_G(14) is False
    assert in_G(255) is True
    assert in_G(0) is False

    with pytest.raises(ValueError, match="Invalid position 256"):
        in_G(256)

    with pytest.raises(ValueError, match="Invalid position -1"):
        in_G(-1)

    # index/position round trip
    for s in range(255):
        p = index_to_position(s)
        assert p == s + 1
        assert position_to_index(p) == s

    for p in range(1, 256):
        s = position_to_index(p)
        assert s == p - 1
        assert index_to_position(s) == p

    # Out of range conversion
    with pytest.raises(ValueError, match="Index s must be in"):
        index_to_position(-1)
    with pytest.raises(ValueError, match="Index s must be in"):
        index_to_position(255)
    with pytest.raises(ValueError, match="Position p must be in"):
        position_to_index(0)
    with pytest.raises(ValueError, match="Position p must be in"):
        position_to_index(256)

    # burn_in_mask known answers
    mask_255 = burn_in_mask(255, k_max=8)
    assert len(mask_255) == 255
    assert not np.any(mask_255[:14])
    assert np.all(mask_255[14:])
    assert int(np.sum(mask_255)) == 241  # |G| = 241


def test_p2_grep_no_duplicate_definitions():
    """Gate P2: Ensure index_to_position, position_to_index, burn_in_mask, in_G are defined ONLY in positions.py."""
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    assert src_dir.exists()

    target_defs = {"index_to_position", "position_to_index", "burn_in_mask", "in_G"}
    found_locations: dict[str, list[str]] = {name: [] for name in target_defs}

    for py_file in src_dir.rglob("*.py"):
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except Exception:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in target_defs:
                rel_path = str(py_file.relative_to(src_dir))
                found_locations[node.name].append(rel_path)

    for name in target_defs:
        locs = found_locations[name]
        assert locs == ["stsae/positions.py"], (
            f"Function '{name}' defined in unexpected location(s): {locs}"
        )


def test_must_fail_p2_grep_duplicate_detector():
    """Must-fail: synthetic duplicate definition must be detected by grep/ast check."""
    synthetic_code = "def in_G(p): return True\n"
    tree = ast.parse(synthetic_code)
    detected = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "in_G":
            detected = True
            break
    assert detected, "Failed to detect synthetic duplicate function definition"


def test_p3_type_and_argument_validation():
    """Gate P3: Type and argument error handling."""
    with pytest.raises(TypeError):
        in_G("15")  # type: ignore

    with pytest.raises(TypeError):
        index_to_position(14.5)  # type: ignore

    with pytest.raises(TypeError):
        position_to_index("20")  # type: ignore

    with pytest.raises(ValueError, match="k_max must be >= 1"):
        burn_in_mask(256, k_max=0)

    with pytest.raises(ValueError, match="Sequence length L must be a non-negative integer"):
        burn_in_mask(-10, k_max=8)


# --- The #41 gate: one token, all three stages' conventions -----------------------------------


def _record(token_ids, p):
    """A behavior record whose span is the single token at original position ``p``."""
    return {
        "text": "fixture window",
        "token_ids": [int(t) for t in token_ids],
        "span": [p, p + 1],
        "label": True,
        "behavior": "position_contract",
        "doc_id": "fixture-0",
    }


class _Passthrough(torch.nn.Module):
    """One transformer block, reduced to the thing the injection hook touches."""

    def forward(self, hidden):
        return hidden


def _toy_model():
    model = torch.nn.Module()
    model.gpt_neox = SimpleNamespace(
        layers=torch.nn.ModuleList([_Passthrough(), _Passthrough()])
    )
    return model


def test_one_fixture_window_lands_on_the_same_token_in_all_three_stages(tiny_acts, tiny_batch, capsys):
    """Known answer (Gate P4): Stage 1's span ``p``, Stage 2's injection site
    ``p`` and Stage 3's index ``s = p - 1`` all name the same original token of
    the same fixture window."""
    w, p = 0, 37  # one window, one token well inside G
    window, token_ids = tiny_acts[w], tiny_batch["token_ids"][w]

    # Stage 1 records the span in p, and the shared filter keeps it.
    rec = _record(token_ids, p)
    assert filter_spans_in_G([rec]) == ([rec], [])
    assert rec["token_ids"][rec["span"][0]] == int(token_ids[p])
    assert in_G(p)

    # Stage 2 injects at p: the hook writes to that token's residual slot only.
    model = _toy_model()
    schedule = torch.zeros(1, window.shape[-1])
    schedule[0, 0] = 1.0
    hidden = window.unsqueeze(0).float().clone()
    # Layer numbers are one-based: layer 1 is the output of block 0.
    spec = InjectionSpec(layer=1, start=p, schedule=schedule, alpha=1.0)
    with injection_hook(model, spec, sequence_length=window.shape[0]):
        steered = model.gpt_neox.layers[0](hidden)
    touched = (steered - hidden).norm(dim=-1)[0].nonzero().flatten().tolist()
    assert touched == [p]

    # Stage 3 computes at s = p - 1, after the sink is dropped and c applied.
    # The loader shuffles whole windows, so find this one and check the row.
    s = position_to_index(p)
    x = next(iter(TensorLoader(tiny_acts, batch_size=tiny_acts.shape[0], seed=0)))
    target = FIXTURE_SCALE_C * tiny_acts[w, 1:].float()
    b = next(i for i in range(x.shape[0]) if torch.allclose(x[i], target, atol=1e-4))
    assert torch.allclose(x[b, s], FIXTURE_SCALE_C * window[p].float(), atol=1e-4)
    assert burn_in_mask(x.shape[1])[s]
    assert index_to_position(s) == p

    with capsys.disabled():
        print(f"\nwindow {w}, token id {int(token_ids[p])}: Stage 1 span p={p}, "
              f"Stage 2 injection start={p}, Stage 3 index s={s} -> same token")


def test_must_fail_a_span_inside_the_burn_in_is_rejected_by_both_stages(tiny_batch, capsys):
    """Must fail: ``p = 3`` is inside the burn-in. Stage 1 drops the record,
    the shared filter logs the count, and Stage 2 raises an error naming the
    position rather than grading a span no model ever fit."""
    # Stage 1's loader pulls in the probe stack (scikit-learn), which the
    # laptop extra does not install; its rule is still part of this gate.
    pytest.importorskip("sklearn", reason="stage 1 needs the eval extra")
    from stsae.measure.run_behavior import _is_bad_record

    token_ids = tiny_batch["token_ids"][0]
    bad, good = _record(token_ids, 3), _record(token_ids, 40)

    # Stage 1's label-blind unit drop.
    assert _is_bad_record({**bad, "t": 3}, "structural", 0, 15) is True
    assert _is_bad_record({**good, "t": 40}, "structural", 0, 15) is False

    # The shared filter: the kept/dropped split, and the count in the log.
    assert filter_spans_in_G([bad, good], "gate") == ([good], [3])
    assert "dropped 1/2" in capsys.readouterr().out

    # Stage 2 refuses a dataset with nothing left, naming the position.
    with pytest.raises(ValueError, match=r"p=3 is outside G"):
        sweep_alpha([bad])
