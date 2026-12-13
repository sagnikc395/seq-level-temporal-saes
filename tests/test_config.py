"""Gate for #4: the accounting sentinels resolve, and an unknown one raises.

Known answer: K=4 with ``n_atoms: param_matched, k: matched`` is M=4096, k=5.
Must fail: a misspelled sentinel raises instead of reaching the model, and the
grid is exactly the 36 rows its header comment claims, in the documented order.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys

import pytest
import yaml

from stsae.data.activations import PINNABLE_FIELDS
from stsae.train.config import expand_grid, load_config, resolve_derived

ACCOUNTING = {"budget_atoms": 16384, "effective_l0_target": 20, "k_max": 8, "burn_in": 14,
               "write_tolerance": 0.1, "enforce_write_budget": True}


def _cfg(**model) -> dict:
    return {"accounting": dict(ACCOUNTING), "model": model}


def test_param_and_l0_matching_known_answer():
    cfg = resolve_derived(_cfg(kernel_width=4, n_atoms="param_matched", k="matched"))
    assert cfg["model"]["n_atoms"] == 4096
    assert cfg["model"]["k"] == 5


@pytest.mark.parametrize(
    "kw,n_atoms,k",
    [(1, 16384, 20), (2, 8192, 10), (4, 4096, 5), (6, 2730, 3.3333), (8, 2048, 2.5)],
)
def test_every_K_in_the_sweep_resolves(kw, n_atoms, k):
    cfg = resolve_derived(_cfg(kernel_width=kw, n_atoms="param_matched", k="matched"))
    assert (cfg["model"]["n_atoms"], cfg["model"]["k"]) == (n_atoms, k)


def test_feature_matched_ignores_K():
    cfg = resolve_derived(_cfg(kernel_width=8, n_atoms="feature_matched", k=20))
    assert cfg["model"]["n_atoms"] == 16384
    assert cfg["model"]["k"] == 20


def test_unknown_sentinel_raises():
    with pytest.raises(ValueError, match="unknown model.n_atoms sentinel"):
        resolve_derived(_cfg(kernel_width=4, n_atoms="typo_matched", k="matched"))
    with pytest.raises(ValueError, match="unknown model.k sentinel"):
        resolve_derived(_cfg(kernel_width=4, n_atoms="param_matched", k="matchd"))


def test_burn_in_must_follow_k_max():
    bad = _cfg(kernel_width=4, n_atoms="param_matched", k="matched")
    bad["accounting"]["burn_in"] = 12
    with pytest.raises(ValueError, match="contradicts k_max"):
        resolve_derived(bad)


def test_K_above_k_max_raises():
    with pytest.raises(ValueError, match="exceeds accounting.k_max"):
        resolve_derived(_cfg(kernel_width=16, n_atoms="param_matched", k="matched"))


# ------------------------------------------------------------------- the grid

EXPECTED_BLOCKS = [("baselines", 6), ("conv_headline", 15), ("conv_pareto", 15)]


def test_grid_is_the_shape_its_comment_claims():
    rows = expand_grid(yaml.safe_load(open("configs/grid.yaml")))
    assert len(rows) == sum(n for _, n in EXPECTED_BLOCKS) == 36
    counts = [(name, sum(r.get("_block") == name for r in rows)) for name, _ in EXPECTED_BLOCKS]
    assert counts == EXPECTED_BLOCKS
    # Cut at #4: the proposal claims neither ablation.
    assert not any(r.get("_block", "").startswith(("conv_feature_matched", "conv_tied")) for r in rows)


def test_grid_launcher_distinguishes_empty_selection_from_invalid_selector(tmp_path, monkeypatch):
    for command, body in {
        "python": f'exec {shlex.quote(sys.executable)} "$@"',
        "sbatch": "exit 99",
        "squeue": "printf '%s\\n' '12345_0|stsae-train|PENDING'",
    }.items():
        executable = tmp_path / command
        executable.write_text(f"#!/bin/sh\n{body}\n")
        executable.chmod(0o755)
    # scripts/slurm/_setup.sh:stsae_activate refuses to run without the shared
    # venv; an empty activate script is enough to source.
    (tmp_path / "venv" / "bin").mkdir(parents=True)
    (tmp_path / "venv" / "bin" / "activate").write_text("")
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("STSAE_ROOT", str(tmp_path))
    monkeypatch.setenv("STSAE_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("STSAE_LOGS", str(tmp_path / "logs"))
    monkeypatch.setenv("STSAE_PI", "pi_test")
    monkeypatch.setenv("NO_PREFLIGHT", "1")
    monkeypatch.setenv("PRINT_ONLY", "1")
    monkeypatch.delenv("FORCE", raising=False)
    monkeypatch.delenv("STSAE_REPO", raising=False)

    launcher = ["bash", "scripts/slurm/train_grid.sh"]
    empty = subprocess.run([*launcher, "0"], capture_output=True, text=True, check=True)
    assert "nothing to submit" in empty.stdout
    ready = subprocess.run([*launcher, "6"], capture_output=True, text=True, check=True)
    assert "array=6" in ready.stdout
    invalid = subprocess.run([*launcher, "unknown"], capture_output=True, text=True)
    assert invalid.returncode != 0
    assert "is not a block, an index or a range" in invalid.stderr


def test_an_index_past_the_end_is_refused_naming_it():
    """The append-only rule's teeth (#52): the one-time reset at 43302c6 shrank
    the index space, so an array id from a stale submit must stop before it
    trains the wrong row -- and the message has to name the index."""
    with pytest.raises(IndexError, match="36"):
        load_config("configs/base.yaml", "configs/grid.yaml", 36)


def test_base_config_is_in_scope():
    cfg = load_config("configs/base.yaml")
    assert cfg["accounting"] == ACCOUNTING
    assert cfg["data"]["drop_sink"] is True
    assert cfg["data"]["scale_c"] is None
    assert "CHANGEME" not in yaml.safe_dump(cfg)


def test_headline_block_covers_the_proposals_K_set():
    ks = {
        load_config("configs/base.yaml", "configs/grid.yaml", i)["model"]["kernel_width"]
        for i in range(36)
        if load_config("configs/base.yaml", "configs/grid.yaml", i).get("_block") == "conv_headline"
    }
    assert ks == {1, 2, 4, 6, 8}


def test_the_provenance_pin_defaults_to_unpinned_and_rejects_a_typo():
    """Known answer: every pinnable field is present and null in the base config,
    so an unpinned run loads any cache. Must fail: a misspelled pin field is a
    config error, not a key the loader silently never compares (#45)."""
    cfg = load_config("configs/base.yaml")
    assert cfg["data"]["pin"] == dict.fromkeys(PINNABLE_FIELDS)
    with pytest.raises(ValueError, match=r"unknown data.pin field\(s\) \['model_sha'\]"):
        load_config("configs/base.yaml", overrides=["data.pin.model_sha=abc"])
