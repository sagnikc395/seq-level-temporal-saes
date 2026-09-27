"""Causal 1D convolutional sparse autoencoder.

Each dictionary atom is a *temporal motif* ``D^(m) in R^{K x d}`` -- a K-step
trajectory through the residual stream -- with a sparse activation trace
``z^(m) in R^L`` saying when that motif fires:

    x_hat[t] = b_dec + sum_m sum_{tau<K} z^(m)[t - tau] D^(m)[tau]

With ``causal=True`` the encoder is left-padded by ``K-1``, so a trace at
position ``t`` sees only inputs ``<= t``.  ``K=1`` reduces the whole thing to a
BatchTopK SAE exactly (PLAN.md 1.3).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .sparsity import auxk_loss, batch_topk, effective_l0, estimate_threshold, threshold_acts, trace_l0


@dataclass
class ConvSAEConfig:
    d_model: int
    n_atoms: int  # M
    kernel_width: int = 4  # K
    k: int = 5  # traces kept per position (trace-L0)
    causal: bool = True
    tied: bool = False
    k_aux: int = 512
    auxk_coeff: float = 1.0 / 32.0
    dead_after_tokens: int = 10_000_000
    threshold_beta: float = 0.999  # EMA for the eval-time threshold
    normalize_decoder: bool = True

    @property
    def n_params_dict(self) -> int:
        return 2 * self.n_atoms * self.kernel_width * self.d_model

    @staticmethod
    def param_matched_atoms(budget_atoms: int, kernel_width: int) -> int:
        """M = 16384 / K keeps 2*M*K*d equal to a 16384-atom BatchTopK SAE."""
        return budget_atoms // kernel_width


@dataclass
class SAEOutput:
    x_hat: Tensor  # [B, L, d]
    acts: Tensor  # [B, M, L]
    pre_acts: Tensor  # [B, M, L]
    loss: Tensor
    mse: Tensor
    auxk: Tensor
    metrics: dict = field(default_factory=dict)


class ConvSAE(nn.Module):
    def __init__(self, cfg: ConvSAEConfig):
        super().__init__()
        self.cfg = cfg
        d, m, kw = cfg.d_model, cfg.n_atoms, cfg.kernel_width

        # conv1d weight: [out=M, in=d, K];  conv_transpose1d weight: [in=M, out=d, K]
        self.W_enc = nn.Parameter(torch.empty(m, d, kw))
        self.W_dec = nn.Parameter(torch.empty(m, d, kw))
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.b_dec = nn.Parameter(torch.zeros(d))

        self._init_weights()

        self.register_buffer("threshold", torch.zeros(()))
        self.register_buffer("tokens_since_fired", torch.zeros(m, dtype=torch.long))

        if cfg.causal:
            # Encoder looks back K-1; the decoder writes a motif *forward* from
            # its firing position, so its crop offset is 0, not pad_left.
            self.pad_left, self.pad_right = kw - 1, 0
            self.dec_offset = 0
        else:
            self.pad_left = (kw - 1) // 2
            self.pad_right = (kw - 1) - self.pad_left
            self.dec_offset = self.pad_left

    # ---------------------------------------------------------------- init

    def _init_weights(self) -> None:
        kw = self.cfg.kernel_width
        # Smoothed random walks along tau: gives kernels a chance to use their
        # temporal extent instead of collapsing to tau=0 (PLAN.md 9).
        w = torch.randn(self.cfg.n_atoms, self.cfg.d_model, kw)
        if kw > 1:
            w = w.cumsum(dim=-1) / torch.arange(1, kw + 1).sqrt()
        w = w / w.flatten(1).norm(dim=1).clamp_min(1e-8)[:, None, None]
        with torch.no_grad():
            self.W_dec.copy_(w)
            self.W_enc.copy_(w.flip(-1) if self.cfg.causal else w.clone())

    @property
    def enc_weight(self) -> Tensor:
        """Tied weights reuse the decoder kernels, time-reversed (ablation only)."""
        return self.W_dec.flip(-1) if self.cfg.tied else self.W_enc

    # ------------------------------------------------------------- encode

    def encode_pre(self, x: Tensor) -> Tensor:
        """``x`` is ``[B, L, d]``; returns pre-activations ``[B, M, L]``."""
        xc = (x - self.b_dec).transpose(1, 2)  # [B, d, L]
        xc = F.pad(xc, (self.pad_left, self.pad_right))
        return F.conv1d(xc, self.enc_weight) + self.b_enc[None, :, None]

    def encode(self, x: Tensor, use_threshold: bool | None = None) -> Tensor:
        pre = self.encode_pre(x)
        if use_threshold is None:
            use_threshold = not self.training
        if use_threshold and float(self.threshold) > 0:
            return threshold_acts(pre, float(self.threshold))
        return batch_topk(pre, self.cfg.k)

    # ------------------------------------------------------------- decode

    def decode_nobias(self, acts: Tensor) -> Tensor:
        """``acts`` ``[B, M, L]`` -> ``[B, d, L]``, no decoder bias."""
        ell = acts.shape[-1]
        full = F.conv_transpose1d(acts, self.W_dec)  # [B, d, L+K-1]
        return full[:, :, self.dec_offset : self.dec_offset + ell]

    def decode(self, acts: Tensor) -> Tensor:
        """Returns ``[B, L, d]`` including the decoder bias."""
        return self.decode_nobias(acts).transpose(1, 2) + self.b_dec

    # ------------------------------------------------------------ forward

    def forward(self, x: Tensor, compute_aux: bool = True) -> SAEOutput:
        kw = self.cfg.kernel_width
        pre = self.encode_pre(x)
        if self.training or float(self.threshold) == 0:
            acts = batch_topk(pre, self.cfg.k)
            self._update_threshold(pre)
        else:
            acts = threshold_acts(pre, float(self.threshold))

        x_hat = self.decode(acts)

        # The first K-1 positions cannot be reconstructed from a causal
        # dictionary alone, so they are masked out of the loss (PLAN.md 2).
        valid = slice(kw - 1, None) if self.cfg.causal else slice(None)
        err = x[:, valid] - x_hat[:, valid]
        mse = err.pow(2).sum(dim=-1).mean()

        auxk = x.new_zeros(())
        if compute_aux and self.training and self.cfg.k_aux > 0:
            dead = self.tokens_since_fired > self.cfg.dead_after_tokens
            residual = (x - x_hat).detach().transpose(1, 2)
            auxk = auxk_loss(residual, pre, dead, self.decode_nobias, self.cfg.k_aux)

        loss = mse + self.cfg.auxk_coeff * auxk

        if self.training:
            self._update_dead(acts, n_tokens=x.shape[0] * x.shape[1])

        with torch.no_grad():
            metrics = {
                "trace_l0": float(trace_l0(acts)),
                "effective_l0": float(effective_l0(acts, kw)),
                "frac_alive": float((self.tokens_since_fired <= self.cfg.dead_after_tokens).float().mean()),
            }
        return SAEOutput(x_hat=x_hat, acts=acts, pre_acts=pre, loss=loss, mse=mse, auxk=auxk, metrics=metrics)

    # ------------------------------------------------------------ bookkeeping

    @torch.no_grad()
    def _update_threshold(self, pre: Tensor) -> None:
        t = estimate_threshold(pre, self.cfg.k)
        beta = self.cfg.threshold_beta
        if float(self.threshold) == 0:
            self.threshold.copy_(t)
        else:
            self.threshold.mul_(beta).add_((1 - beta) * t)

    @torch.no_grad()
    def _update_dead(self, acts: Tensor, n_tokens: int) -> None:
        fired = (acts != 0).any(dim=0).any(dim=-1)
        self.tokens_since_fired += n_tokens
        self.tokens_since_fired[fired] = 0

    # ------------------------------------------------- kernel normalization

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Project each kernel back to unit Frobenius norm."""
        if not self.cfg.normalize_decoder:
            return
        norms = self.W_dec.flatten(1).norm(dim=1).clamp_min(1e-8)
        self.W_dec.div_(norms[:, None, None])

    @torch.no_grad()
    def project_decoder_grad_(self) -> None:
        """Remove the component of the gradient parallel to each kernel.

        Without this, Adam spends its step budget on the norm that
        :meth:`normalize_decoder_` immediately discards.
        """
        if not self.cfg.normalize_decoder or self.W_dec.grad is None:
            return
        g = self.W_dec.grad.flatten(1)
        w = self.W_dec.flatten(1)
        g -= (g * w).sum(dim=1, keepdim=True) * w
        self.W_dec.grad.copy_(g.view_as(self.W_dec))

    # ------------------------------------------------------------- exports

    @torch.no_grad()
    def kernels(self) -> Tensor:
        """Motif dictionary as ``[M, K, d]`` -- the form used by clamping."""
        return self.W_dec.detach().permute(0, 2, 1).contiguous()
