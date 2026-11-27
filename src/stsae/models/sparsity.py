"""Sparsity primitives shared by every arm: BatchTopK, AuxK, L0 accounting.

Everything here operates on a pre-activation tensor of shape ``[B, M, L]``
(batch, dictionary atoms, positions).  A plain BatchTopK SAE is the ``L=1``
special case, so the two architectures share one code path and one set of
tests -- which is what makes the K=1 identity gate (PLAN.md 1.3) meaningful.
"""

from __future__ import annotations

import torch
from torch import Tensor


def batch_topk(pre_acts: Tensor, k: float) -> Tensor:
    """Keep the ``round(k * B * L)`` largest positive pre-activations in the batch.

    ``k`` may be fractional: K=8 at an effective L0 of 20 needs k = 20/8 = 2.5, which an integer k cannot express.
    The cast is exact for any integer ``k``.

    Sparsity is enforced over the flattened ``(m, t)`` axis pooled across the
    batch, so individual positions may use more or fewer than ``k`` atoms while
    the batch mean is exactly ``k`` (the BatchTopK definition of Bussmann et al.).
    """
    b, m, ell = pre_acts.shape
    n_total = int(round(k * b * ell))
    if n_total >= pre_acts.numel():
        return torch.relu(pre_acts)
    # Pool over the batch: a single threshold for the whole step.
    pooled = torch.relu(pre_acts).reshape(-1)
    thresh = torch.topk(pooled, n_total, sorted=True).values[-1]
    acts = torch.where(pre_acts >= thresh, pre_acts, pre_acts.new_zeros(()))
    return torch.relu(acts)


def threshold_acts(pre_acts: Tensor, threshold: float) -> Tensor:
    """Eval-time sparsification: a fixed global threshold, no batch coupling."""
    return torch.relu(pre_acts) * (pre_acts > threshold)


def estimate_threshold(pre_acts: Tensor, k: int) -> Tensor:
    """Smallest kept pre-activation under :func:`batch_topk`, for the EMA."""
    acts = batch_topk(pre_acts, k)
    positive = acts[acts > 0]
    if positive.numel() == 0:
        return pre_acts.new_zeros(())
    return positive.min().detach()


def effective_l0(acts: Tensor, kernel_width: int) -> Tensor:
    """Mean number of ``(m, tau)`` pairs writing to a given output position.

    ``acts`` is the trace tensor ``[B, M, L]``; a trace firing at position ``t``
    contributes to outputs ``t .. t+K-1``.  For ``K=1`` this collapses to the
    usual per-token L0.  Measured, never assumed (PLAN.md 1.1).
    """
    b, m, ell = acts.shape
    mask = (acts != 0).to(torch.float32).reshape(b * m, 1, ell)
    ones = mask.new_ones(1, 1, kernel_width)
    # Left-pad so output position t sums the traces at t-K+1 .. t.
    padded = torch.nn.functional.pad(mask, (kernel_width - 1, 0))
    counts = torch.nn.functional.conv1d(padded, ones)  # [B*M, 1, L]
    per_pos = counts.reshape(b, m, ell).sum(dim=1)  # [B, L]
    return per_pos.mean()


def trace_l0(acts: Tensor) -> Tensor:
    """Mean number of active traces per position (== k by construction)."""
    return (acts != 0).to(torch.float32).sum(dim=1).mean()


def auxk_loss(
    residual: Tensor,
    pre_acts: Tensor,
    dead_mask: Tensor,
    decode_fn,
    k_aux: int = 512,
) -> Tensor:
    """AuxK (Gao et al. 2024): let dead atoms explain the residual error.

    ``decode_fn`` maps a sparse trace tensor ``[B, M, L]`` to a reconstruction
    ``[B, d, L]`` *without* the decoder bias, so the aux path reconstructs the
    residual directly.
    """
    n_dead = int(dead_mask.sum().item())
    if n_dead == 0:
        return residual.new_zeros(())
    k_aux = min(k_aux, n_dead)
    masked = torch.where(dead_mask[None, :, None], pre_acts, pre_acts.new_full((), -torch.inf))
    b, m, ell = pre_acts.shape
    flat = masked.transpose(1, 2).reshape(b * ell, m)
    vals, idx = torch.topk(flat, k_aux, dim=-1)
    sparse = torch.zeros_like(flat).scatter_(-1, idx, torch.relu(vals))
    sparse = sparse.reshape(b, ell, m).transpose(1, 2)
    recon = decode_fn(sparse)
    return (recon - residual).pow(2).sum(dim=1).mean()
