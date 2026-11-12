"""Arm 7: a Conv-SAE kernel as a steering schedule (PLAN.md 3.2, H4)."""

from __future__ import annotations


def assert_kernel_window_k(behavior: str, behavior_k: int, kernel_k: int) -> None:
    """Reject a Stage 3 kernel whose width differs from the behavior window."""
    if behavior_k != kernel_k:
        raise ValueError(
            f"K mismatch for {behavior}: behavior window K={behavior_k}, "
            f"exported kernel K={kernel_k}"
        )


def select_kernel(*args, **kwargs):
    raise NotImplementedError("#24")


def build_kernel_schedule(*args, **kwargs):
    raise NotImplementedError("#24")


