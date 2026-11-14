"""Difference-in-means directions for Stage 2 (PLAN.md 3.2, issue #18).

Inputs are activation windows ``[N, K, d]``, already aligned to each example's
behavior span, and one binary label per window.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


@dataclass
class DirectionEstimate:
    schedule: Tensor
    n_positive: int
    n_negative: int
    split_half_cosine: Tensor


def _estimate(activations: Tensor, labels: Tensor, min_positives: int) -> DirectionEstimate:
    if activations.ndim != 3 or activations.shape[1] == 0 or activations.shape[2] == 0:
        raise ValueError("activations must have shape [N, K, d]")
    labels = torch.as_tensor(labels, device=activations.device, dtype=torch.bool)
    if labels.ndim != 1 or labels.shape[0] != activations.shape[0]:
        raise ValueError("labels must have one value per activation window")
    positive = labels.nonzero().flatten()
    negative = (~labels).nonzero().flatten()
    if positive.numel() < min_positives:
        raise ValueError(f"need at least {min_positives} positive examples, got {positive.numel()}")
    if negative.numel() == 0:
        raise ValueError("direction requires at least one negative example")

    schedule = activations[positive].mean(0) - activations[negative].mean(0)
    halves = []
    for parity in (0, 1):
        pos, neg = activations[positive[parity::2]], activations[negative[parity::2]]
        if not len(pos) or not len(neg):
            raise ValueError("split-half check requires both labels in each half")
        halves.append(pos.mean(0) - neg.mean(0))
    a, b = halves
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    return DirectionEstimate(schedule, positive.numel(), negative.numel(), cosine)


def diff_in_means_window(activations: Tensor, labels: Tensor, min_positives: int = 100) -> DirectionEstimate:
    """Estimate ``W[k] = mean(pos[k]) - mean(neg[k])`` and its split-half cosine."""
    return _estimate(activations, labels, min_positives)


def diff_in_means_single(activations: Tensor, labels: Tensor, min_positives: int = 100) -> DirectionEstimate:
    """Estimate a single-position direction, returned as a ``[1, d]`` schedule."""
    return _estimate(activations[:, :1], labels, min_positives)


def cached_directions(
    activations: Tensor,
    labels: Tensor,
    cache_dir: str | Path,
    *,
    behavior: str,
    layer: int,
    split: str,
    single: bool = False,
    min_positives: int = 100,
) -> DirectionEstimate:
    """Load or save an estimate keyed by behavior, layer, K, and split."""
    k = 1 if single else activations.shape[1]
    path = Path(cache_dir) / f"{behavior}-layer{layer}-K{k}-{split}.pt"
    if path.exists():
        saved = torch.load(path, map_location=activations.device, weights_only=True)
        return DirectionEstimate(**saved)
    estimate = (diff_in_means_single if single else diff_in_means_window)(activations, labels, min_positives)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(estimate.__dict__, path)
    return estimate
