"""BatchTopK SAE baseline.

Deliberately written as a plain dense autoencoder rather than as a thin wrapper
over :class:`ConvSAE`, so that the K=1 identity gate (PLAN.md 1.3) compares two
independent implementations and can actually catch a harness bug.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .conv_sae import SAEOutput
from .sparsity import (
    auxk_loss,
    batch_topk,
    estimate_threshold,
    recon_loss,
    threshold_acts,
    trace_l0,
    write_budget_metrics,
)


@dataclass
class BatchTopKSAEConfig:
    d_model: int
    n_atoms: int = 16384
    k: float = 20
    k_max: int = 8  # the sweep's largest K; G is the same positions here as at K=8 (PLAN.md 3.3)
    k_aux: int = 512
    auxk_coeff: float = 1.0 / 32.0
    dead_after_tokens: int = 10_000_000
    threshold_beta: float = 0.999
    normalize_decoder: bool = True
    kernel_width: int = 1  # always 1; kept so eval code can stay architecture-agnostic
    causal: bool = True


class BatchTopKSAE(nn.Module):
    def __init__(self, cfg: BatchTopKSAEConfig):
        super().__init__()
        assert cfg.kernel_width == 1, "BatchTopKSAE is token-local by definition"
        self.cfg = cfg
        d, m = cfg.d_model, cfg.n_atoms

        self.W_enc = nn.Parameter(torch.empty(m, d))
        self.W_dec = nn.Parameter(torch.empty(m, d))
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.b_dec = nn.Parameter(torch.zeros(d))

        w = torch.randn(m, d)
        w = w / w.norm(dim=1, keepdim=True)
        with torch.no_grad():
            self.W_dec.copy_(w)
            self.W_enc.copy_(w.clone())

        self.register_buffer("threshold", torch.zeros(()))
        self.register_buffer("tokens_since_fired", torch.zeros(m, dtype=torch.long))

    # ---------------------------------------------------------------- core

    def encode_pre(self, x: Tensor) -> Tensor:
        """``x`` ``[B, L, d]`` -> pre-activations ``[B, M, L]``."""
        return torch.einsum("bld,md->bml", x - self.b_dec, self.W_enc) + self.b_enc[None, :, None]

    def encode(self, x: Tensor, use_threshold: bool | None = None) -> Tensor:
        pre = self.encode_pre(x)
        if use_threshold is None:
            use_threshold = not self.training
        if use_threshold:
            return threshold_acts(pre, float(self.threshold))
        return batch_topk(pre, self.cfg.k)

    def states(self, acts: Tensor) -> Tensor:
        """What the decoder actually reads.  Token-local here, so the codes
        themselves; the Persistent arm overrides it with its per-feature EMA."""
        return acts

    def decode_nobias(self, acts: Tensor) -> Tensor:
        return torch.einsum("bml,md->bdl", acts, self.W_dec)

    def decode(self, acts: Tensor) -> Tensor:
        return self.decode_nobias(acts).transpose(1, 2) + self.b_dec

    def forward(self, x: Tensor, compute_aux: bool = True) -> SAEOutput:
        pre = self.encode_pre(x)
        if self.training:
            acts = batch_topk(pre, self.cfg.k)
            self._update_threshold(pre)
        else:
            acts = threshold_acts(pre, float(self.threshold))

        written = self.states(acts)
        x_hat = self.decode(written)
        # K=1 does not exempt the baseline from the burn-in: the comparison is
        # only honest if both arms are scored on the same G (PLAN.md 3.3, #26).
        mse = recon_loss(x, x_hat, self.cfg.k_max)

        auxk = x.new_zeros(())
        if compute_aux and self.training and self.cfg.k_aux > 0:
            dead = self.tokens_since_fired > self.cfg.dead_after_tokens
            residual = (x - x_hat).detach().transpose(1, 2)
            auxk = auxk_loss(residual, pre, dead, self.decode_nobias, self.cfg.k_aux)

        loss = mse + self.cfg.auxk_coeff * auxk

        if self.training:
            self._update_dead(acts, n_tokens=x.shape[0] * x.shape[1])

        with torch.no_grad():
            # The three sparsity numbers are measured, never assumed equal
            # (PLAN.md 3.3): `written` is `acts` for a token-local arm and the
            # EMA state for the Persistent arm, whose state L0 is far larger.
            metrics = {
                "trace_l0": float(trace_l0(acts)),
                "effective_l0": float(trace_l0(written)),
                "frac_alive": float((self.tokens_since_fired <= self.cfg.dead_after_tokens).float().mean()),
                **write_budget_metrics(written, self.cfg.kernel_width, self.cfg.k_max),
            }
        return SAEOutput(x_hat=x_hat, acts=acts, pre_acts=pre, loss=loss, mse=mse, auxk=auxk, metrics=metrics)

    # ---------------------------------------------------------- bookkeeping

    @torch.no_grad()
    def _update_threshold(self, pre: Tensor) -> None:
        t = estimate_threshold(pre, self.cfg.k)
        if float(self.threshold) == 0:
            self.threshold.copy_(t)
        else:
            self.threshold.mul_(self.cfg.threshold_beta).add_((1 - self.cfg.threshold_beta) * t)

    @torch.no_grad()
    def _update_dead(self, acts: Tensor, n_tokens: int) -> None:
        fired = (acts != 0).any(dim=0).any(dim=-1)
        self.tokens_since_fired += n_tokens
        self.tokens_since_fired[fired] = 0

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        if self.cfg.normalize_decoder:
            self.W_dec.div_(self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))

    @torch.no_grad()
    def project_decoder_grad_(self) -> None:
        if not self.cfg.normalize_decoder or self.W_dec.grad is None:
            return
        g, w = self.W_dec.grad, self.W_dec
        g -= (g * w).sum(dim=1, keepdim=True) * w

    @torch.no_grad()
    def kernels(self) -> Tensor:
        """``[M, 1, d]`` so downstream code can treat it as a K=1 Conv-SAE."""
        return self.W_dec.detach()[:, None, :].contiguous()
