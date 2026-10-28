"""Eval-side contracts: motif taxonomy, clamping arms, make_tables."""

from __future__ import annotations

import subprocess
import sys

import torch

from stsae.steer.clamping import ARMS, build_trajectory
from stsae.eval.motifs import classify, effective_duration, energy_profile, participation_ratio, taxonomy


def _planted(kind: str, m: int = 8, kw: int = 8, d: int = 16) -> torch.Tensor:
    base = torch.randn(m, kw, d)
    if kind == "onset":
        w = torch.tensor([1.0] + [0.02] * (kw - 1))
    elif kind == "offset":
        w = torch.tensor([0.02] * (kw - 1) + [1.0])
    elif kind == "sustained":
        w = torch.ones(kw)
    elif kind == "ramp":
        w = torch.linspace(0.2, 1.0, kw)
    else:  # oscillatory
        w = 0.6 + 0.4 * torch.sin(torch.arange(kw).float() * 2.0)
    base = base / base.norm(dim=-1, keepdim=True)
    return base * w[None, :, None]


def test_classify_recovers_planted_shapes():
    for kind in ("onset", "offset", "sustained", "ramp", "oscillatory"):
        labels = classify(energy_profile(_planted(kind)))
        assert labels.count(kind) >= 6, f"{kind}: {labels}"


def test_effective_duration_bounds():
    for kind in ("onset", "sustained"):
        dur = effective_duration(energy_profile(_planted(kind, kw=8)))
        assert (dur >= 1 - 1e-4).all() and (dur <= 8 + 1e-4).all()
    onset = effective_duration(energy_profile(_planted("onset", kw=8))).mean()
    sustained = effective_duration(energy_profile(_planted("sustained", kw=8))).mean()
    assert onset < sustained


def test_participation_ratio_detects_rank_one():
    direction = torch.randn(1, 1, 16)
    rank1 = direction * torch.linspace(1.0, 0.3, 8)[None, :, None]
    assert float(participation_ratio(rank1)) < 1.05
    assert float(participation_ratio(torch.randn(1, 8, 16))) > 2.0


def test_taxonomy_flags_collapse():
    assert taxonomy(_planted("onset", m=32))["collapsed_to_K1"] is True
    assert taxonomy(_planted("sustained", m=32))["collapsed_to_K1"] is False


def test_clamping_arms_are_norm_matched():
    kernels = torch.randn(10, 4, 16)
    ref = kernels[3].norm()
    for arm in ARMS:
        traj = build_trajectory(kernels, 3, arm, generator=torch.Generator().manual_seed(0))
        assert traj.shape == (4, 16)
        torch.testing.assert_close(traj.norm(), ref, atol=1e-5, rtol=1e-5)


def test_static_tau0_arm_is_actually_constant():
    kernels = torch.randn(4, 5, 8)
    traj = build_trajectory(kernels, 1, "static_tau0")
    assert torch.allclose(traj[0], traj[-1])
    assert not torch.allclose(build_trajectory(kernels, 1, "trajectory")[0],
                              build_trajectory(kernels, 1, "trajectory")[-1])


def test_make_tables_runs_against_dummy_results(tmp_path):
    subprocess.run([sys.executable, "scripts/make_dummy_results.py"], check=True)
    out = subprocess.run(
        [sys.executable, "analysis/make_tables.py", "--results", "results", "--out", str(tmp_path)],
        check=True, capture_output=True, text=True,
    )
    assert (tmp_path / "table1_core.tex").exists(), out.stderr
