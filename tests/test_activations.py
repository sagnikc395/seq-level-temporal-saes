"""The #25 gate: ``x_s = c * h_{s+1}``.

Position 0 is the attention sink and is dropped; a single fixed ``c`` replaces
any per-batch normalisation; SAE index ``s`` is original position ``p = s + 1``
and the conversion goes through one helper (PLAN.md 3.3).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from stsae.data.activations import (
    FIXTURE_SCALE_C,
    X_NORM_TOL,
    TensorLoader,
    XConvention,
    fixed_scale_c,
)
from stsae.eval.core import patch_outside_sink
from stsae.positions import index_to_position
from stsae.train.config import resolve_derived

SRC = Path(__file__).resolve().parents[1] / "src"


def test_the_fixture_has_an_attention_sink(tiny_acts, capsys):
    """Known answer: position 0's norm is >= 5x the median position's."""
    norms = tiny_acts.float().norm(dim=-1)
    sink = float(norms[:, 0].mean())
    median = float(norms[:, 1:].median())
    with capsys.disabled():
        print(f"\nsink ||h_0|| = {sink:.3f}, median ||h_p|| (p >= 1) = {median:.3f}, "
              f"ratio = {sink / median:.1f}x")
    assert sink / median >= 5.0


def test_dropping_the_sink_hits_the_configured_target(tiny_acts, capsys):
    """Known answer: with the sink gone and the fixed c, E||x||_2 == sqrt(d)
    within 2% -- and the committed constant is the one the fixture implies."""
    d = tiny_acts.shape[-1]
    post = tiny_acts[:, 1:].float()
    assert fixed_scale_c(d, float(post.norm(dim=-1).mean())) == pytest.approx(FIXTURE_SCALE_C, rel=1e-4)

    x = next(iter(TensorLoader(tiny_acts, batch_size=8, seed=0))).float()
    assert x.shape[1] == tiny_acts.shape[1] - 1
    got, want = float(x.norm(dim=-1).mean()), math.sqrt(d)
    with capsys.disabled():
        print(f"E||x||_2 = {got:.3f}, target sqrt(d) = {want:.3f} "
              f"({abs(got - want) / want:.2%} off, tol {X_NORM_TOL:.0%})")
    assert abs(got - want) / want <= X_NORM_TOL


def test_keeping_the_sink_with_the_standard_c_is_a_mismatch(tiny_acts):
    """Must fail: ``drop_sink: false`` plus the standard c leaves the sink's
    ~10x norm in E||x||, and that is an error, not a quietly different run."""
    loader = TensorLoader(tiny_acts, batch_size=8, seed=0, scale=FIXTURE_SCALE_C, drop_sink=False)
    with pytest.raises(ValueError, match="off the target"):
        next(iter(loader))


def test_a_scale_from_the_wrong_model_is_a_mismatch(tiny_acts):
    """Must fail: the check is on x, so a c carried over from another model or
    layer is caught even though the sink was dropped correctly."""
    loader = TensorLoader(tiny_acts, batch_size=8, seed=0, scale=2 * FIXTURE_SCALE_C)
    with pytest.raises(ValueError, match="off the target"):
        next(iter(loader))


def test_the_scale_is_not_re_estimated_per_run(tiny_acts):
    """``c`` is a constant: two loaders over different batches of the same data
    use the same scale, or the K=1 identity gate drifts with the batch."""
    a = TensorLoader(tiny_acts, batch_size=4, seed=1)
    b = TensorLoader(tiny_acts[:8], batch_size=4, seed=2)
    assert a.scale == b.scale == FIXTURE_SCALE_C


def test_index_to_position_is_the_only_conversion_and_is_not_off_by_one(tiny_batch):
    """Must fail: an off-by-one is caught against the fixture's own token ids.

    ``x_s`` is built from ``h_{s+1}``, so the token that produced SAE index
    ``s`` is ``token_ids[:, s + 1]`` -- the helper's answer, and nothing else.
    """
    ids = tiny_batch["token_ids"]
    x_ids = ids[:, 1:]  # the same drop the loader applies
    for s in (0, 1, 13, 14, 100, x_ids.shape[1] - 1):
        p = index_to_position(s)
        assert torch.equal(x_ids[:, s], ids[:, p])
        for wrong in (p - 1, p + 1):
            if 0 <= wrong < ids.shape[1] and not torch.equal(ids[:, wrong], ids[:, p]):
                assert not torch.equal(x_ids[:, s], ids[:, wrong])

    # G starts at s = 14, which is p = 15 -- the bound Stage 1 and Stage 2 filter on.
    assert index_to_position(14) == 15


def test_the_convention_is_applied_in_exactly_one_place():
    """Three loaders, one rule.  A second copy of ``h[:, 1:]`` or of a scale
    multiply is how the arms drift apart (PLAN.md 3.3)."""
    path = SRC / "stsae" / "data" / "activations.py"
    tree = ast.parse(path.read_text())
    loaders = {n.name: ast.unparse(n) for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name.endswith("Loader")}
    assert set(loaders) == {"CachedShardLoader", "OnTheFlyLoader", "TensorLoader"}
    for name, body in loaders.items():
        assert "[:, 1:]" not in body, f"{name}: the sink drop belongs to XConvention only"
        assert "* self.scale" not in body, f"{name}: the fixed scale belongs to XConvention only"

    defs = [n.name for f in SRC.rglob("*.py")
            for n in ast.walk(ast.parse(f.read_text()))
            if isinstance(n, ast.ClassDef) and n.name == "XConvention"]
    assert defs == ["XConvention"]


def test_the_check_is_the_one_place_the_target_lives(tiny_acts):
    """``XConvention.check`` returns the relative error, so a caller that wants
    to report it does not re-derive sqrt(d)."""
    d = tiny_acts.shape[-1]
    conv = XConvention(FIXTURE_SCALE_C, drop_sink=True, d_model=d)
    assert conv(tiny_acts.float()).shape[1] == tiny_acts.shape[1] - 1
    assert conv.check(torch.full((2, 4, d), math.sqrt(d) / math.sqrt(d) * 1.0)) is not None


def test_resolve_derived_rejects_an_unusable_scale():
    """Must fail: both settings are config, so a typo is a config error."""
    base = {"model": {"kernel_width": 1, "n_atoms": 16, "k": 4}}
    cfg = resolve_derived({**base, "data": {}})
    assert {k: cfg["data"][k] for k in ("drop_sink", "scale_c")} == {"drop_sink": True, "scale_c": None}

    with pytest.raises(ValueError, match="data.scale_c"):
        resolve_derived({**base, "data": {"scale_c": -1}})
    with pytest.raises(ValueError, match="data.scale_c"):
        resolve_derived({**base, "data": {"scale_c": "7.58"}})
    with pytest.raises(ValueError, match="data.drop_sink"):
        resolve_derived({**base, "data": {"drop_sink": "no"}})


def test_cache_scale_is_measured_over_the_positions_that_survive():
    """``c`` divides into the mean norm of x, not of h: measuring it with the
    sink included biases it low by the sink's share."""
    d, n = 8, 256
    h = np.ones((4, n, d), dtype=np.float32) / math.sqrt(d)
    h[:, 0] *= 10.0
    post = float(np.linalg.norm(h[:, 1:], axis=-1).mean())
    with_sink = float(np.linalg.norm(h, axis=-1).mean())
    assert fixed_scale_c(d, post) == pytest.approx(math.sqrt(d))
    assert fixed_scale_c(d, with_sink) < 0.99 * fixed_scale_c(d, post)


def test_no_patch_touches_the_sink():
    """Known answer: a reconstruction patch replaces ``h_{s+1}`` and leaves
    ``h_0`` alone, so the zero baseline measures the SAE's error and not the
    damage of destroying the sink."""
    hidden = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    recon = torch.zeros(2, 4, 3)
    patched = patch_outside_sink(hidden, recon)
    assert torch.equal(patched[:, 0], hidden[:, 0])
    assert torch.equal(patched[:, 1:], recon)


def test_a_patch_of_the_wrong_length_is_rejected():
    """Must fail: a full-length replacement means the sink went through the SAE."""
    hidden = torch.zeros(2, 5, 3)
    with pytest.raises(ValueError, match="expected 4"):
        patch_outside_sink(hidden, torch.zeros(2, 5, 3))
