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


def _build_prompting(alpha: float | None) -> None:
    if alpha is not None:
        raise ValueError("prompting has no injection alpha")
    return None


def _build_baseline_feature(
    alpha: float | None,
    K: int | None,
    dictionary: Tensor | Mapping[str, Tensor] | None,
    feature_index: int | None,
) -> Tensor:
    if K is None or isinstance(K, bool) or not isinstance(K, int) or K < 1:
        raise ValueError("K must be a positive integer")
    if alpha is None:
        raise ValueError("baseline feature arms require alpha")
    if dictionary is None or feature_index is None:
        raise ValueError("baseline feature arm requires a dictionary and feature_index")
    if (
        not isinstance(dictionary, Tensor)
        or dictionary.ndim != 2
        or not dictionary.shape[0]
    ):
        raise ValueError("baseline directions must have shape [M, d]")
    if (
        isinstance(feature_index, bool)
        or not isinstance(feature_index, int)
        or not 0 <= feature_index < dictionary.shape[0]
    ):
        raise ValueError("feature_index is outside the baseline dictionary")
    schedule = dictionary[feature_index].unsqueeze(0).expand(K, -1).clone()
    return rescale_to_alpha(schedule, alpha)


def _build_conv_kernel(
    K: int | None,
    dictionary: Tensor | Mapping[str, Tensor] | None,
    behavior: str,
) -> Tensor:
    if dictionary is not None:
        kernels = dictionary["W_dec"] if isinstance(dictionary, Mapping) else dictionary
        if not isinstance(kernels, Tensor) or kernels.ndim != 3:
            raise ValueError("arm 7 dictionary W_dec must have shape [M, K, d]")
        if K is None:
            raise ValueError("arm 7 requires the requested window K")
        assert_kernel_window_k(behavior, K, kernels.shape[1])
    raise NotImplementedError("#24")


def _injection_parameters(alpha: float | None, K: int | None) -> tuple[float, int]:
    if K is None or isinstance(K, bool) or not isinstance(K, int) or K < 1:
        raise ValueError("K must be a positive integer")
    if alpha is None:
        raise ValueError("injection arms require alpha")
    return alpha, K


def _single_direction(v: Tensor | None) -> Tensor:
    if v is None:
        raise ValueError("single-position arms require v")
    if v.ndim == 1:
        v = v.unsqueeze(0)
    if v.ndim != 2 or v.shape[0] != 1 or v.shape[1] == 0:
        raise ValueError("v must have shape [d] or [1, d]")
    return v


def _build_single(alpha: float | None, K: int | None, v: Tensor | None) -> Tensor:
    alpha, K = _injection_parameters(alpha, K)
    direction = _single_direction(v)
    schedule = torch.cat(
        (direction, direction.new_zeros(K - 1, direction.shape[1])), dim=0
    )
    return rescale_to_alpha(schedule, alpha)


def _build_repeated_single(
    alpha: float | None, K: int | None, v: Tensor | None
) -> Tensor:
    alpha, K = _injection_parameters(alpha, K)
    direction = _single_direction(v)
    schedule = direction.expand(K, -1).clone()
    return rescale_to_alpha(schedule, alpha)


def _window_parameters(
    alpha: float | None, K: int | None, W: Tensor | None
) -> tuple[float, int, Tensor]:
    alpha, K = _injection_parameters(alpha, K)
    if W is None:
        raise ValueError("window arms require W")
    return alpha, K, _window(W, K, "W")


def _build_window(alpha: float | None, K: int | None, W: Tensor | None) -> Tensor:
    alpha, K, W = _window_parameters(alpha, K, W)
    return rescale_to_alpha(W, alpha)


def _build_first_slice(
    alpha: float | None, K: int | None, W: Tensor | None
) -> Tensor:
    alpha, K, W = _window_parameters(alpha, K, W)
    schedule = torch.cat((W[:1], W.new_zeros(K - 1, W.shape[1])), dim=0)
    return rescale_to_alpha(schedule, alpha)


def _build_later_slices(
    alpha: float | None, K: int | None, W: Tensor | None
) -> Tensor:
    alpha, _, W = _window_parameters(alpha, K, W)
    schedule = torch.cat((W.new_zeros(1, W.shape[1]), W[1:]), dim=0)
    return rescale_to_alpha(schedule, alpha)


def build_schedule(
    arm: str | int,
    alpha: float | None = None,
    K: int | None = None,
    v: Tensor | None = None,
    W: Tensor | None = None,
    dictionary: Tensor | Mapping[str, Tensor] | None = None,
    feature_index: int | None = None,
    behavior: str = "behavior",
) -> Tensor | None:
    """Build an arm's ``[K,d]`` schedule and match its total norm to ``alpha``.

    ``v`` is the single-position estimate from #18; ``W`` is its window
    estimate. Arm 8 is prompting and therefore returns no injection schedule.
    Arm 6 repeats one selected baseline decoder direction across the window.
    """
    name = _arm_name(arm)
    match name:
        case "prompting":
            return _build_prompting(alpha)
        case "baseline_feature":
            return _build_baseline_feature(alpha, K, dictionary, feature_index)
        case "conv_kernel":
            return _build_conv_kernel(K, dictionary, behavior)
        case "single":
            return _build_single(alpha, K, v)
        case "repeated_single":
            return _build_repeated_single(alpha, K, v)
        case "window":
            return _build_window(alpha, K, W)
        case "first_slice":
            return _build_first_slice(alpha, K, W)
        case "later_slices":
            return _build_later_slices(alpha, K, W)
        case _:
            raise AssertionError(f"unhandled arm {name!r}")
