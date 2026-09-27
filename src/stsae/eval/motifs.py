"""Motif taxonomy and temporal-extent analysis -- the Conv-specific novelty,
and the early-warning system for the main risk (PLAN.md 3.4, 9).

If >90% of kernels come back ``onset``, the temporal capacity is unused and the
premise is in trouble.  Run this on the *first* Conv-SAE checkpoint, not the last.
"""

from __future__ import annotations

from collections import Counter

import torch
from torch import Tensor

CLASSES = ("onset", "offset", "sustained", "ramp", "oscillatory")


def energy_profile(kernels: Tensor) -> Tensor:
    """``[M, K, d]`` -> ``[M, K]`` of ``||D^(m)_tau||_2``, normalized to sum 1."""
    e = kernels.norm(dim=-1)
    return e / e.sum(dim=1, keepdim=True).clamp_min(1e-8)


def tau_entropy(profile: Tensor) -> Tensor:
    """Entropy of the energy profile over tau, in nats.  0 = all mass at one lag."""
    p = profile.clamp_min(1e-12)
    return -(p * p.log()).sum(dim=1)


def effective_duration(profile: Tensor) -> Tensor:
    """``exp(H)``: the number of lags a kernel effectively occupies, in [1, K]."""
    return tau_entropy(profile).exp()


def participation_ratio(kernels: Tensor) -> Tensor:
    """PR of each kernel's singular values: 1 = a single direction rotating in
    time (rank-1), >1 = genuinely multi-directional (PLAN.md 3.4)."""
    s = torch.linalg.svdvals(kernels.float())  # [M, min(K, d)]
    s2 = s.pow(2)
    return s2.sum(dim=1).pow(2) / s2.pow(2).sum(dim=1).clamp_min(1e-12)


def classify(profile: Tensor, flat_tol: float = 0.15, n_sign_changes: int = 2) -> list[str]:
    """Label each kernel by the shape of its energy over tau.

    - ``onset``: mass concentrated at tau=0
    - ``offset``: mass concentrated at tau=K-1
    - ``sustained``: near-flat
    - ``ramp``: monotone in tau, neither end dominant
    - ``oscillatory``: multiple sign changes in the first difference
    """
    m, kw = profile.shape
    if kw == 1:
        return ["onset"] * m
    uniform = 1.0 / kw
    deadband = 0.01 * uniform
    labels = []
    diffs = profile[:, 1:] - profile[:, :-1]
    for i in range(m):
        p = profile[i]
        argmax = int(p.argmax())
        if float((p - uniform).abs().max()) < flat_tol * uniform:
            labels.append("sustained")
            continue
        if argmax == 0 and float(p[0]) > 2 * uniform:
            labels.append("onset")
            continue
        if argmax == kw - 1 and float(p[-1]) > 2 * uniform:
            labels.append("offset")
            continue
        # Deadbanded sign of the first difference: float noise on a flat tail
        # must not read as oscillation.
        d = diffs[i]
        sign = torch.where(d.abs() < deadband, torch.zeros_like(d), d.sign())
        nz = sign[sign != 0]
        changes = int((nz[1:] != nz[:-1]).sum()) if nz.numel() > 1 else 0
        if changes >= n_sign_changes:
            labels.append("oscillatory")
        elif bool((d >= -deadband).all()) or bool((d <= deadband).all()):
            labels.append("ramp")
        else:
            labels.append("onset" if argmax < kw / 2 else "offset")
    return labels


def taxonomy(kernels: Tensor, alive_mask: Tensor | None = None) -> dict:
    """Full motif report for one dictionary.  Flat keys, so it drops straight
    into ``metrics.json``."""
    if alive_mask is not None:
        kernels = kernels[alive_mask.bool()]
    profile = energy_profile(kernels)
    labels = classify(profile)
    counts = Counter(labels)
    n = max(len(labels), 1)
    dur = effective_duration(profile)
    pr = participation_ratio(kernels)
    out = {f"motif_frac_{c}": counts.get(c, 0) / n for c in CLASSES}
    out.update(
        {
            "motif_n": n,
            "tau_entropy_mean": float(tau_entropy(profile).mean()),
            "effective_duration_mean": float(dur.mean()),
            "effective_duration_median": float(dur.median()),
            "participation_ratio_mean": float(pr.mean()),
            "energy_at_tau0_mean": float(profile[:, 0].mean()),
            "collapsed_to_K1": counts.get("onset", 0) / n > 0.9,
        }
    )
    return out
