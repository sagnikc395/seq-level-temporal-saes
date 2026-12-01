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
ONSET_LIMIT = 0.90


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
    """PR of each kernel's singular values: 1 = one direction scaled over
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
    # At K=2, twice uniform would make an endpoint label unreachable.
    endpoint_mass = min(2 * uniform, 0.75)
    deadband = 0.01 * uniform
    labels = []
    diffs = profile[:, 1:] - profile[:, :-1]
    for i in range(m):
        p = profile[i]
        argmax = int(p.argmax())
        if float((p - uniform).abs().max()) < flat_tol * uniform:
            labels.append("sustained")
            continue
        if argmax == 0 and float(p[0]) > endpoint_mass:
            labels.append("onset")
            continue
        if argmax == kw - 1 and float(p[-1]) > endpoint_mass:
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


def taxonomy(kernels: Tensor) -> dict:
    """Full motif report for one dictionary.  Flat keys, so it drops straight
    into ``metrics.json``."""
    profile = energy_profile(kernels)
    entropy = tau_entropy(profile)
    dur = entropy.exp()
    pr = participation_ratio(kernels)
    out = motif_fractions(profile)
    out.update(
        {
            "motif_n": max(len(profile), 1),
            "tau_entropy_mean": float(entropy.mean()),
            "effective_duration_mean": float(dur.mean()),
            "effective_duration_median": float(dur.median()),
            "participation_ratio_mean": float(pr.mean()),
            "energy_at_tau0_mean": float(profile[:, 0].mean()),
            "collapsed_to_K1": out["motif_frac_onset"] > ONSET_LIMIT,
        }
    )
    return out


def motif_fractions(profile: Tensor) -> dict[str, float]:
    counts = Counter(classify(profile))
    return {f"motif_frac_{kind}": counts[kind] / max(len(profile), 1) for kind in CLASSES}


def log_onset(run_id: str, step: int | None, width: int, fraction: float) -> bool:
    print(f"[temporal-use] {run_id} step={step} K={width} onset_fraction={fraction:.6f}", flush=True)
    collapsed = width > 1 and fraction > ONSET_LIMIT
    if collapsed:
        print(
            f"WARNING: {run_id} step={step} K={width}: {fraction:.2%} onset exceeds "
            f"{ONSET_LIMIT:.0%}. Temporal-use gate failed.",
            flush=True,
        )
    return collapsed
