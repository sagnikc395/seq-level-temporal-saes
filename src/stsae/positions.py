# Written to the #41 spec; #25 adopts `index_to_position` as Stage 3's one
# reporting conversion rather than adding a second helper. Do not copy elsewhere.
"""Shared position mapping and burn-in helpers adhering to the #41 position contract.

Contract:
- Original token position p in [0, 255] (p=0 is the attention sink).
- SAE sequence index s in [0, 254], where x_s = c * h_{s+1}, so s = p - 1 and p = s + 1.
- Evaluation region G = {p : 15 <= p <= 255} (or {s : 14 <= s <= 254}), |G| = 241.

Which index a stored field uses is named in PLAN.md 3.3 ("The one position
contract") and results/SCHEMA.md; `data/behaviors/*.jsonl` spans are p, Stage 2
injects at p, Stage 3 computes at s and reports over G.
"""

from __future__ import annotations

import numpy as np

#: First token position inside G.  `in_G` and every stage filter read the rule
#: from here, so "p < 15" has one home (#41).
G_MIN_P = 15


def index_to_position(s: int) -> int:
    """Convert SAE sequence index s (0..254) to original token position p = s + 1 (1..255)."""
    if not isinstance(s, (int, np.integer)):
        raise TypeError(f"Index s must be an integer, got {type(s)}")
    if s < 0 or s > 254:
        raise ValueError(f"Index s must be in [0, 254], got {s}")
    return int(s + 1)


def position_to_index(p: int) -> int:
    """Convert original token position p (1..255) to SAE sequence index s = p - 1 (0..254)."""
    if not isinstance(p, (int, np.integer)):
        raise TypeError(f"Position p must be an integer, got {type(p)}")
    if p < 1 or p > 255:
        raise ValueError(f"Position p must be in [1, 255], got {p}")
    return int(p - 1)


def in_G(p: int) -> bool:
    """Return True iff token position p is in evaluation region G (15 <= p <= 255).

    Raises ValueError if p < 0 or p > 255.
    """
    if not isinstance(p, (int, np.integer)):
        raise TypeError(f"Position p must be an integer, got {type(p)}")
    if p < 0 or p > 255:
        raise ValueError(f"Invalid position {p}; must be in [0, 255]")
    return G_MIN_P <= p <= 255


def require_in_G(p: int, what: str = "position") -> int:
    """Return ``p``, or raise ``ValueError`` naming it when it falls outside G.

    The error names the position because the failure this guards is an
    off-by-one: a span inside the burn-in scores against activations no model
    ever fit, and the number it produces is plausible (#41).
    """
    if not in_G(p):
        raise ValueError(
            f"{what} p={p} is outside G: positions p < {G_MIN_P} are burn-in and "
            "carry no loss and no metric (PLAN.md 3.3)"
        )
    return int(p)


def burn_in_mask(L: int, k_max: int = 8) -> np.ndarray:
    """Return a 1D boolean numpy array of length L where True indicates indices outside burn-in.

    Burn-in length is B = 2 * k_max - 2 (B = 14 for k_max = 8).
    Indices s >= B are True; indices s < B are False.
    """
    if not isinstance(L, (int, np.integer)) or L < 0:
        raise ValueError(f"Sequence length L must be a non-negative integer, got {L}")
    if not isinstance(k_max, (int, np.integer)) or k_max < 1:
        raise ValueError(f"k_max must be >= 1, got {k_max}")

    b = 2 * int(k_max) - 2
    mask = np.zeros(int(L), dtype=bool)
    if b < L:
        mask[b:] = True
    return mask


def g_region(L: int, k_max: int = 8) -> slice:
    """``G`` as a slice over the position axis of a length-``L`` tensor.

    ``burn_in_mask`` is the definition of the burn-in; ``G`` is a suffix of the
    window, so the slice is the same mask in the form tensors want -- and it
    keeps positions adjacent, which metrics like smoothness need.  Derived from
    the mask rather than from ``2 * k_max - 2`` again: one rule, one place
    (PLAN.md 3.3).
    """
    mask = burn_in_mask(L, k_max)
    if not mask.any():
        raise ValueError(
            f"sequence length L={L} does not reach the burn-in B={2 * int(k_max) - 2}: "
            "G is empty, so there is no loss and no metric to report (PLAN.md 3.3)"
        )
    return slice(int(mask.argmax()), None)
