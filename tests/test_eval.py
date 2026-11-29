"""Eval-side contracts: motif taxonomy, clamping arms, make_tables."""

from __future__ import annotations

import csv
import subprocess
import sys

import pytest
import torch

from stsae.steer.clamping import ARMS, build_trajectory
from stsae.eval.motifs import classify, effective_duration, energy_profile, participation_ratio, taxonomy
from stsae.eval.temporal_use import across_lag_cosine_median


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
    for kind in ("onset", "offset"):
        assert classify(energy_profile(_planted(kind, kw=2))) == [kind] * 8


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


def test_across_lag_cosine_uses_signed_nonzero_pairs():
    kernels = torch.tensor([[[1., 0.], [2., 0.], [0., 0.]],
                            [[1., 0.], [0., 1.], [-1., 0.]]])
    assert across_lag_cosine_median(kernels) == pytest.approx(0)
    assert across_lag_cosine_median(kernels[:1]) == pytest.approx(1)
    assert across_lag_cosine_median(kernels[:, :1]) is None


@pytest.mark.parametrize(("onset_count", "exit_code"), [(9, 0), (10, 1)])
def test_first_checkpoint_reports_and_gates_onset(tmp_path, capsys, onset_count, exit_code):
    from stsae.train.loop import TrainState, _save_ckpt

    run_dir = tmp_path / "fixture-conv"
    run_dir.mkdir()
    ckpt_dir = tmp_path / "external"
    ckpt_dir.mkdir()
    model = torch.nn.Module()
    # Conv checkpoint layout is [M, d, K].
    model.W_dec = torch.nn.Parameter(torch.ones(10, 3, 4))
    model.kernels = lambda: model.W_dec.detach().transpose(1, 2)
    opt = torch.optim.Adam(model.parameters())
    with torch.no_grad():
        model.W_dec[:onset_count, :, 1:] = 0.02
    _save_ckpt(ckpt_dir, model, opt, TrainState(step=2), run_dir.name)
    with torch.no_grad():
        model.W_dec.fill_(1.0)
    for step in (5, 10, 11):
        _save_ckpt(ckpt_dir, model, opt, TrainState(step=step), run_dir.name)
    assert {p.name for p in ckpt_dir.iterdir()} == {"step_2.pt", "step_10.pt", "step_11.pt"}
    train_log = capsys.readouterr().out
    assert f"step=2 K=4 onset_fraction={onset_count / 10:.6f}" in train_log
    assert ("Temporal-use gate failed" in train_log) == bool(exit_code)

    result = subprocess.run(
        [sys.executable, "-m", "stsae.evaluate", "--results", str(tmp_path),
         "--first-checkpoint", "--runs", run_dir.name, "--ckpt-dir", str(ckpt_dir)],
        capture_output=True, text=True,
    )
    assert result.returncode == exit_code, result.stdout + result.stderr
    assert ("Temporal-use gate failed" in result.stdout) == bool(exit_code)
    assert f"onset_fraction={onset_count / 10:.6f}" in result.stdout
    stage = tmp_path / "stage3"
    with (stage / "temporal_use.csv").open() as stream:
        row, = csv.DictReader(stream)
    assert row["run_id"] == run_dir.name
    assert row["step"] == "2"
    assert float(row["motif_frac_onset"]) == pytest.approx(onset_count / 10)
    assert float(row["participation_ratio_mean"]) == pytest.approx(1)
    assert float(row["across_lag_cosine_median"]) == pytest.approx(1)
    assert (stage / "effective_duration.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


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
