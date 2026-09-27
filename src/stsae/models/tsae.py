"""Temporal SAE (Bhalla & Oesterling et al., ICLR 2026) -- the loss-side arm.

Same token-local dictionary as BatchTopK, plus a temporal contrastive term on a
designated *high-level* split of the atoms (the first ``hi_frac`` of them),
pushing those features to activate consistently across adjacent tokens.

NOTE: this is a reimplementation from the paper.  Before it counts as a repro,
diff it against the authors' release (AI4LIFE-GROUP/temporal-saes) and check
the FVE/L0 numbers against their released Pythia-160m SAEs.  Budget 2 days,
then fall back to their checkpoints and say so in the paper (PLAN.md 9).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .conv_sae import SAEOutput
from .sae import BatchTopKSAE, BatchTopKSAEConfig


@dataclass
class TSAEConfig(BatchTopKSAEConfig):
    hi_frac: float = 0.20  # 20/80 high-level / low-level split
    alpha: float = 1.0  # temporal contrastive coefficient
    temperature: float = 0.1
    n_negatives: int = 64


class TSAE(BatchTopKSAE):
    def __init__(self, cfg: TSAEConfig):
        super().__init__(cfg)
        self.cfg: TSAEConfig = cfg
        self.n_hi = max(1, int(round(cfg.hi_frac * cfg.n_atoms)))

    def temporal_contrastive(self, acts: Tensor) -> Tensor:
        """InfoNCE with adjacent positions as positives, random ones as negatives."""
        b, _, ell = acts.shape
        if ell < 2:
            return acts.new_zeros(())
        f = acts[:, : self.n_hi, :].transpose(1, 2)  # [B, L, n_hi]
        f = F.normalize(f, dim=-1, eps=1e-8)

        anchor = f[:, :-1]  # [B, L-1, n_hi]
        positive = f[:, 1:]
        pos_sim = (anchor * positive).sum(-1) / self.cfg.temperature  # [B, L-1]

        flat = f.reshape(b * ell, -1)
        idx = torch.randint(0, b * ell, (b, ell - 1, self.cfg.n_negatives), device=f.device)
        neg = flat[idx]  # [B, L-1, n_neg, n_hi]
        neg_sim = (anchor[:, :, None, :] * neg).sum(-1) / self.cfg.temperature

        logits = torch.cat([pos_sim[..., None], neg_sim], dim=-1)
        target = torch.zeros(logits.shape[:-1], dtype=torch.long, device=f.device)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))

    def forward(self, x: Tensor, compute_aux: bool = True) -> SAEOutput:
        out = super().forward(x, compute_aux=compute_aux)
        contrastive = self.temporal_contrastive(out.acts)
        out.loss = out.loss + self.cfg.alpha * contrastive
        out.metrics["temporal_contrastive"] = float(contrastive)
        return out
