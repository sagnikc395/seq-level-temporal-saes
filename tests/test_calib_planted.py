"""Planted-motif calibration data (#16, C2): the motifs are really there, and the within-window shuffle really removes them.

known answer: `plant_motifs` equals a naive loop built from the same draws; a planted motif's j-th direction at t+j co-occurs with
its 0-th direction at t in the natural order. must fail: after `permute_within_windows` that co-occurrence is gone, so a shuffle
that left motifs intact (planting after, or no shuffle) would be caught.
"""
import importlib.util
from pathlib import Path

import torch

from stsae.data.activations import permute_within_windows

spec = importlib.util.spec_from_file_location("mcc", Path(__file__).parents[1] / "scripts/stage1_cook/make_calib_cache.py")
mcc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mcc)
D, L, N = 64, 40, 512


def test_plant_matches_naive_loop() -> None:
    g = torch.Generator().manual_seed(0)
    motifs = mcc.make_motifs(D, 1.0, g)
    x = torch.randn(6, L, D, generator=g)
    out = mcc.plant_motifs(x, motifs, torch.Generator().manual_seed(1))
    g2 = torch.Generator().manual_seed(1)
    onset = torch.rand(6, L, generator=g2) < mcc.ONSET_P
    mid = torch.randint(0, motifs.shape[0], (6, L), generator=g2)
    ref = x.clone()
    for n in range(6):
        for t in range(L):
            if onset[n, t]:
                for j in range(mcc.K):
                    if t + j < L:
                        ref[n, t + j] += motifs[mid[n, t], j]
    assert torch.allclose(out, ref, atol=1e-5)
    assert abs(float(motifs.norm(dim=-1).mean()) - D ** 0.5) < 1e-4          # lam=1 -> norm sqrt(d)


def _cooccur(x: torch.Tensor, motifs: torch.Tensor) -> float:
    """mean over motifs of corr_t( <x_t, m_0>, <x_{t+1}, m_1> ) pooled over windows."""
    s0 = torch.einsum("nld,md->nlm", x, motifs[:, 0]); s1 = torch.einsum("nld,md->nlm", x, motifs[:, 1])
    # one correlation per motif m: <x_t, m_0> against <x_{t+1}, m_1>, pooled over windows and positions
    a = s0[:, :-1].reshape(-1, motifs.shape[0]); b = s1[:, 1:].reshape(-1, motifs.shape[0])
    a, b = a - a.mean(0), b - b.mean(0)
    return float(((a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0))).mean())


def test_shuffle_removes_planted_motifs() -> None:
    g = torch.Generator().manual_seed(0)
    motifs = mcc.make_motifs(D, 1.0, g)
    x = mcc.plant_motifs(torch.randn(N, L, D, generator=g) * 0.2, motifs, g)
    nat = _cooccur(x, motifs)
    shuf = _cooccur(permute_within_windows(x, torch.Generator().manual_seed(2), start=0), motifs)
    assert nat > 0.08, nat                      # the motif is there
    assert abs(shuf) < 0.02, shuf              # and the shuffle removed it
