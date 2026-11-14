"""Residual-stream injection hooks for generation, with norm accounting (PLAN.md 3.2).

The hook tracks the KV-cache offset so each schedule slice lands at its
absolute sequence position. ``sequence_length`` is the total planned length,
including the prompt.

Ticket: #17.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from typing import Generator

import torch
from torch import Tensor

from ..eval.core import _resolve_block


@dataclass(frozen=True)
class InjectionSpec:
    layer: int
    start: int
    schedule: Tensor
    alpha: float


def rescale_to_alpha(schedule: Tensor, alpha: float) -> Tensor:
    """Return a schedule with Frobenius norm ``alpha``."""
    if schedule.ndim != 2 or min(schedule.shape) == 0 or not schedule.is_floating_point():
        raise ValueError("schedule must be a floating-point [K, d] tensor")
    if not isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if not torch.isfinite(schedule).all():
        raise ValueError("schedule must contain only finite values")
    if alpha == 0:
        return torch.zeros_like(schedule)
    norm = schedule.norm()
    if norm == 0:
        raise ValueError("cannot rescale a zero schedule to positive alpha")
    return schedule * (alpha / norm)


class _Injector:
    def __init__(self, schedule: Tensor, start: int):
        self.schedule = schedule
        self.start = start
        self.offset = 0

    def __call__(self, _module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if not isinstance(hidden, Tensor) or hidden.ndim != 3:
            raise ValueError("transformer block must return [batch, sequence, d] hidden states")
        if hidden.shape[-1] != self.schedule.shape[-1]:
            raise ValueError("schedule width does not match residual width")

        length = hidden.shape[1]
        injected = hidden
        for tau, direction in enumerate(self.schedule):
            position = self.start + tau - self.offset
            if 0 <= position < length:
                if injected is hidden:
                    injected = hidden.clone()
                injected[:, position, :] += direction.to(device=hidden.device, dtype=hidden.dtype)
        self.offset += length
        return (injected,) + output[1:] if isinstance(output, tuple) else injected


@contextmanager
def injection_hook(model, spec: InjectionSpec, sequence_length: int) -> Generator[None, None, None]:
    """Install an injection hook for a generation call and always remove it.

    ``start`` and ``sequence_length`` use absolute token positions, including
    the prompt. Transformer layer numbers are one-based, matching the model
    hidden-state convention used elsewhere in the repository.
    """
    if spec.layer < 1:
        raise ValueError("layer must be a one-based positive index")
    if spec.start < 0:
        raise ValueError("start must be nonnegative")
    schedule = rescale_to_alpha(spec.schedule, spec.alpha)
    if sequence_length < 0 or spec.start + schedule.shape[0] > sequence_length:
        raise ValueError("schedule exceeds the remaining sequence")
    try:
        block = _resolve_block(model, spec.layer)
    except IndexError as exc:
        raise ValueError(f"layer {spec.layer} is outside the model") from exc

    if spec.alpha == 0:
        yield
        return
    handle = block.register_forward_hook(_Injector(schedule, spec.start))
    try:
        yield
    finally:
        handle.remove()
