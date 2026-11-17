"""Synthetic Stage 2 test fixture; never treat these records as reportable behaviors.

Each positive activation window is its paired negative window plus the returned
known ``[K, d]`` offset. Records follow the frozen behavior schema.
"""

from __future__ import annotations

import torch
from torch import Tensor


def make_synthetic_behavior(
    n_pairs: int = 128,
    K: int = 4,
    d_model: int = 32,
    seed: int = 0,
) -> tuple[list[dict], Tensor, Tensor]:
    """Return schema records, aligned activation windows ``[N, K, d]``, and offset."""
    if n_pairs < 100:
        raise ValueError("n_pairs must be at least 100 for the direction estimator")
    if K < 1 or d_model < 1:
        raise ValueError("K and d_model must be positive")

    generator = torch.Generator().manual_seed(seed)
    negative = torch.randn(n_pairs, K, d_model, generator=generator)
    offset = torch.randn(K, d_model, generator=generator)
    windows = torch.stack((negative, negative + offset), dim=1).flatten(0, 1)
    records = []
    for pair in range(n_pairs):
        for label in (False, True):
            records.append({
                "text": f"Synthetic fixture pair {pair}, label {int(label)}",
                "token_ids": list(range(K)),
                "span": [0, K],
                "label": label,
                "behavior": "synthetic_fixture",
                "doc_id": f"synthetic-{pair}-{int(label)}",
                "pair_id": pair,
                "synthetic": True,
            })
    return records, windows, offset
