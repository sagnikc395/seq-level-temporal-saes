"""Dynamic Motif Clamping: inject a motif's *unrolled trajectory* into the
forward pass instead of a static vector (PLAN.md 3.6).

    x_{T+tau} <- x_{T+tau} + alpha * D^(m*)_tau,   tau = 0 .. K-1

The control arms are the whole point -- a full-trajectory win means nothing
without the tau=0-held-constant and random-kernel arms next to it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..eval.core import _resolve_block

ARMS = ("trajectory", "static_tau0", "random_kernel", "time_averaged", "shuffled_tau")


def build_trajectory(kernels: Tensor, motif: int, arm: str, generator: torch.Generator | None = None) -> Tensor:
    """Return the ``[K, d]`` injection schedule for one control arm.

    Every arm is norm-matched to the true trajectory, so differences cannot be
    explained by injection magnitude.
    """
    d_motif = kernels[motif]  # [K, d]
    kw = d_motif.shape[0]
    if arm == "trajectory":
        traj = d_motif
    elif arm == "static_tau0":
        traj = d_motif[0:1].expand(kw, -1).clone()
    elif arm == "random_kernel":
        other = torch.randint(0, kernels.shape[0], (1,), generator=generator).item()
        traj = kernels[other].clone()
    elif arm == "time_averaged":
        traj = d_motif.mean(dim=0, keepdim=True).expand(kw, -1).clone()
    elif arm == "shuffled_tau":
        perm = torch.randperm(kw, generator=generator)
        traj = d_motif[perm].clone()
    else:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    return traj * (d_motif.norm() / traj.norm().clamp_min(1e-8))


@dataclass
class ClampSpec:
    layer: int
    trajectory: Tensor  # [K, d]
    alpha: float
    start: int  # absolute position where tau=0 lands


class _Clamper:
    """Forward hook that adds ``alpha * traj[tau]`` at the right absolute
    positions, tracking the KV-cache offset across generation steps."""

    def __init__(self, spec: ClampSpec):
        self.spec = spec
        self.offset = 0

    def __call__(self, _mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        length = h.shape[1]
        kw = self.spec.trajectory.shape[0]
        for tau in range(kw):
            pos = self.spec.start + tau - self.offset
            if 0 <= pos < length:
                h[:, pos] = h[:, pos] + self.spec.alpha * self.spec.trajectory[tau].to(h.dtype).to(h.device)
        self.offset += length
        return (h,) + out[1:] if isinstance(out, tuple) else h


@torch.no_grad()
def generate_clamped(lm, tokenizer, prompt: str, spec: ClampSpec | None, max_new_tokens: int = 48, **gen_kwargs) -> str:
    ids = tokenizer(prompt, return_tensors="pt").to(lm.device)
    handle = None
    if spec is not None:
        block = _resolve_block(lm, spec.layer)
        handle = block.register_forward_hook(_Clamper(spec))
    try:
        out = lm.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, **gen_kwargs)
    finally:
        if handle is not None:
            handle.remove()
    return tokenizer.decode(out[0], skip_special_tokens=True)


@torch.no_grad()
def perplexity(lm, tokenizer, texts: list[str], device: str | None = None) -> float:
    """Δppl on non-targeted tokens is the metric that makes the claim falsifiable:
    multi-token clamping should steer *without* static clamping's fluency collapse."""
    device = device or lm.device
    total, n = 0.0, 0
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        if ids.shape[1] < 2:
            continue
        loss = lm(ids, labels=ids).loss
        total += float(loss) * (ids.shape[1] - 1)
        n += ids.shape[1] - 1
    return float(torch.tensor(total / max(n, 1)).exp())
