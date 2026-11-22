"""The eight Stage 2 intervention arms (PLAN.md 3.2, issue #19)."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from stsae.config import ARMS
from stsae.steer.inject import rescale_to_alpha
from stsae.steer.kernel_arm import assert_kernel_window_k


def _arm_name(arm: str | int) -> str:
    if isinstance(arm, int) and not isinstance(arm, bool):
        arm = next((name for name, number in ARMS.items() if number == arm), "")
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {sorted(ARMS)}")
    return arm


def _window(tensor: Tensor, K: int, name: str) -> Tensor:
    if tensor.ndim != 2 or tensor.shape[0] != K or tensor.shape[1] == 0:
        raise ValueError(f"{name} must have shape [K, d] with K={K}")
    return tensor


def per_slice_norms(schedule: Tensor) -> Tensor:
    """Return each position's L2 norm in a finite ``[K, d]`` schedule."""
    if (
        schedule.ndim != 2
        or min(schedule.shape) == 0
        or not schedule.is_floating_point()
        or not torch.isfinite(schedule).all()
    ):
        raise ValueError("schedule must be a finite floating-point [K, d] tensor")
    return schedule.norm(dim=1)


def build_schedule(
    arm: str | int,
    alpha: float | None = None,
    K: int | None = None,
    v: Tensor | None = None,
    W: Tensor | None = None,
    dictionary: Tensor | Mapping[str, Tensor] | None = None,
    behavior: str = "behavior",
) -> Tensor | None:
    """Build an arm's ``[K,d]`` schedule and match its total norm to ``alpha``.

    ``v`` is the single-position estimate from #18; ``W`` is its window
    estimate. Arm 8 is prompting and therefore returns no injection schedule.
    """
    name = _arm_name(arm)
    if name == "prompting":
        if alpha is not None:
            raise ValueError("prompting has no injection alpha")
        return None
    if name == "baseline_feature":
        raise NotImplementedError("#23")
    if name == "conv_kernel":
        if dictionary is not None:
            kernels = dictionary["W_dec"] if isinstance(dictionary, Mapping) else dictionary
            if not isinstance(kernels, Tensor) or kernels.ndim != 3:
                raise ValueError("arm 7 dictionary W_dec must have shape [M, K, d]")
            if K is None:
                raise ValueError("arm 7 requires the requested window K")
            assert_kernel_window_k(behavior, K, kernels.shape[1])
        raise NotImplementedError("#24")
    if K is None or isinstance(K, bool) or not isinstance(K, int) or K < 1:
        raise ValueError("K must be a positive integer")
    if alpha is None:
        raise ValueError("injection arms require alpha")

    if name in {"single", "repeated_single"}:
        if v is None:
            raise ValueError(f"arm {name!r} requires v")
        if v.ndim == 1:
            v = v.unsqueeze(0)
        if v.ndim != 2 or v.shape[0] != 1 or v.shape[1] == 0:
            raise ValueError("v must have shape [d] or [1, d]")
        schedule = v.expand(K, -1).clone() if name == "repeated_single" else torch.cat(
            (v, v.new_zeros(K - 1, v.shape[1])), dim=0
        )
    else:
        if W is None:
            raise ValueError(f"arm {name!r} requires W")
        W = _window(W, K, "W")
        if name == "window":
            schedule = W
        elif name == "first_slice":
            schedule = torch.cat((W[:1], W.new_zeros(K - 1, W.shape[1])), dim=0)
        else:  # later_slices
            schedule = torch.cat((W.new_zeros(1, W.shape[1]), W[1:]), dim=0)
    return rescale_to_alpha(schedule, alpha)
