"""Tests for shared positions helper (spec #41, Gates P1–P3)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from stsae.positions import (
    burn_in_mask,
    in_G,
    index_to_position,
    position_to_index,
)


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
