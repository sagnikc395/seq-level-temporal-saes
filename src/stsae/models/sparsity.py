"""Sparsity primitives shared by every arm: BatchTopK, AuxK, L0 accounting.

Everything here operates on a pre-activation tensor of shape ``[B, M, L]``
(batch, dictionary atoms, positions).  A plain BatchTopK SAE is the ``L=1``
special case, so the two architectures share one code path and one set of
tests -- which is what makes the K=1 identity gate (PLAN.md 1.3) meaningful.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..positions import burn_in_mask, g_region


def batch_topk(pre_acts: Tensor, k: float) -> Tensor:
    """Keep the ``k * B * L`` largest positive pre-activations in the batch.

    Sparsity is enforced over the flattened ``(m, t)`` axis pooled across the
    batch, so individual positions may use more or fewer than ``k`` atoms while
    the batch mean is exactly ``k`` (the BatchTopK definition of Bussmann et al.).

    ``k`` may be fractional: the budget ``k_bar = 20/K`` is not an integer at
    ``K in {3, 6, 7, 8}``, and pooling over the batch is exactly what makes a
    non-integer per-position mean expressible (PLAN.md 3.3).
    """
    b, m, ell = pre_acts.shape
    n_total = max(1, round(k * b * ell))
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


def estimate_threshold(pre_acts: Tensor, k: float) -> Tensor:
    """Smallest kept pre-activation under :func:`batch_topk`, for the EMA."""
    acts = batch_topk(pre_acts, k)
    positive = acts[acts > 0]
    if positive.numel() == 0:
        return pre_acts.new_zeros(())
    return positive.min().detach()


def recon_loss(x: Tensor, x_hat: Tensor, k_max: int = 8) -> Tensor:
    """``L_recon`` over ``G`` only, for every arm and every ``K`` (PLAN.md 3.3).

        L_recon = 1/(|G||B|) * sum_b sum_{s in G} || x_{b,s} - x_hat_{b,s} ||^2

    ``x`` and ``x_hat`` are ``[B, L, d]``.  The burn-in prefix is excluded
    because each active feature writes ``K`` overlapping clips, so ``x_hat_s``
    depends on ``x_{s-2K+2:s}`` and those inputs are all real only for
    ``s >= 2*K_max - 2``.  It is the *same* ``G`` at every ``K`` including
    ``K=1``, which is what makes the arms comparable; the region comes from the
    one burn-in helper, never from a second copy of the rule.
    """
    g = g_region(x.shape[1], k_max)
    return (x[:, g] - x_hat[:, g]).pow(2).sum(dim=-1).mean()


def write_counts(acts: Tensor, kernel_width: int) -> Tensor:
    """Per-position write count ``n_s = sum_m sum_{tau<K} 1[z_{s-tau}^(m) != 0]``.

    ``acts`` is the trace tensor ``[B, M, L]``; a trace firing at position ``t``
    contributes to outputs ``t .. t+K-1``.  Returns ``[B, L]``.
    """
    b, m, ell = acts.shape
    mask = (acts != 0).to(torch.float32).reshape(b * m, 1, ell)
    ones = mask.new_ones(1, 1, kernel_width)
    # Left-pad so output position t sums the traces at t-K+1 .. t.
    padded = torch.nn.functional.pad(mask, (kernel_width - 1, 0))
    counts = torch.nn.functional.conv1d(padded, ones)  # [B*M, 1, L]
    return counts.reshape(b, m, ell).sum(dim=1)  # [B, L]


def effective_l0(acts: Tensor, kernel_width: int) -> Tensor:
    """Mean ``n_s`` over *every* position.

    For ``K=1`` this collapses to the usual per-token L0.  Measured, never
    assumed (PLAN.md 1.1).  The budget check uses :func:`measured_writes`
    instead, which restricts to ``G``.
    """
    return write_counts(acts, kernel_width).mean()


def measured_writes(acts: Tensor, kernel_width: int, k_max: int = 8) -> tuple[float, Tensor]:
    """Mean and distribution of ``n_s`` over ``G`` only (PLAN.md 3.3).

    Positions before the burn-in ``B = 2*k_max - 2`` see a truncated history, so
    their write count is mechanically low; the ``20 +/- 10%`` budget is defined
    on ``G`` and measured there.  Returns ``(mean, values)`` with ``values``
    the flat tensor of per-``(window, position)`` counts over ``G``.
    """
    counts = write_counts(acts, kernel_width)
    ell = counts.shape[-1]
    mask = torch.as_tensor(burn_in_mask(ell, k_max), device=counts.device)
    if not bool(mask.any()):
        raise ValueError(
            f"sequence length L={ell} does not reach the burn-in B={2 * k_max - 2}: "
            "G is empty, so there is nothing to measure (PLAN.md 3.3)"
        )
    values = counts[:, mask].reshape(-1)
    return float(values.mean()), values


def write_budget_metrics(acts: Tensor, kernel_width: int, k_max: int = 8) -> dict:
    """``{"measured_writes_mean": ...}`` for a forward pass's metric dict.

    Empty when the batch is shorter than the burn-in, which only happens in
    unit tests -- every real window is 256 long (PLAN.md 3.3).
    """
    if not burn_in_mask(acts.shape[-1], k_max).any():
        return {}
    return {"measured_writes_mean": measured_writes(acts, kernel_width, k_max)[0]}


def check_write_budget(
    measured: float, target: float = 20.0, tol: float = 0.1, context: str = ""
) -> None:
    """Abort unless the measured mean ``n_s`` is within ``tol`` of ``target``.

    Overlap must not buy capacity: ``k_bar = target / K`` only matches the
    baseline if the writes it actually produces do (PLAN.md 3.3).  This is a
    hard failure, never a warning -- a run whose budget drifted is not
    comparable to the baseline, so there is nothing to salvage from it.
    """
    lo, hi = target * (1 - tol), target * (1 + tol)
    if not lo <= measured <= hi:
        where = f" [{context}]" if context else ""
        raise ValueError(
            f"write budget violated{where}: measured mean n_s = {measured:.4f}, "
            f"outside {target:g} +/- {tol:.0%} = [{lo:.2f}, {hi:.2f}] (PLAN.md 3.3)"
        )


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
