"""Compare the independent dense and convolutional K=1 SAEs on G."""

from __future__ import annotations

import math

import torch

from ..positions import g_region
from .core import fve


METRIC_ATOL = {"fve": 1e-4, "trace_l0": 1e-4, "effective_l0": 1e-4, "frac_alive": 1e-6}


@torch.no_grad()
def check_k1_identity(dense, conv, loader, n_batches: int = 64, *, compare_outputs: bool = False) -> dict:
    """Score both models on the same batches of scaled activations.

    Compare feature-by-feature codes and reconstructions when weights are shared.
    Independently trained dictionaries are compared by their aggregate metrics.
    """
    if n_batches < 1:
        raise ValueError("K=1 identity requires at least one batch")
    for field in ("d_model", "n_atoms", "k", "k_max"):
        if getattr(dense.cfg, field) != getattr(conv.cfg, field):
            raise ValueError(f"K=1 identity requires matching {field}")
    if dense.cfg.kernel_width != 1 or conv.cfg.kernel_width != 1:
        raise ValueError("K=1 identity requires two K=1 models")

    models = {"batchtopk": dense.eval(), "conv": conv.eval()}
    totals = {arm: {"fve": 0.0, "trace_l0": 0.0} for arm in models}
    fired = {arm: model.threshold.new_zeros(model.cfg.n_atoms, dtype=torch.bool) for arm, model in models.items()}
    batches = iter(loader)
    for _ in range(n_batches):
        x = next(batches).float()
        g = g_region(x.shape[1], dense.cfg.k_max)
        outputs = []
        for arm, model in models.items():
            codes = model.encode(x, use_threshold=True)
            recon = model.decode(codes)[:, g]
            codes = codes[..., g]
            active = codes != 0
            totals[arm]["fve"] += fve(x[:, g], recon)
            totals[arm]["trace_l0"] += float(active.sum(dim=1, dtype=torch.int32).float().mean())
            fired[arm] |= active.any(dim=2).any(dim=0)
            if compare_outputs:
                outputs.append((codes, recon))
            del codes, recon, active
        if compare_outputs:
            for label, a, b in zip(("codes", "reconstructions"), *outputs):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-6,
                                           msg=lambda msg: f"K=1 {label} differ on G\n{msg}")

    scores = {}
    for arm, total in totals.items():
        l0 = total["trace_l0"] / n_batches
        # At K=1 each active trace writes exactly once, at its own position.
        scores[arm] = {"fve": total["fve"] / n_batches, "trace_l0": l0,
                       "effective_l0": l0, "frac_alive": float(fired[arm].float().mean())}

    failures = []
    for metric, atol in METRIC_ATOL.items():
        a, b = scores["batchtopk"][metric], scores["conv"][metric]
        if not (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= atol):
            failures.append(f"{metric}: batchtopk={a:.8g}, conv={b:.8g}, tolerance={atol:g}")
    if failures:
        raise AssertionError("K=1 identity failed on G: " + "; ".join(failures))
    return scores
