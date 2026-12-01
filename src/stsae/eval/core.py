"""Core SAE health metrics: the T-SAE Table-1 analogue plus the two metrics
that paper omits (loss recovered / KL, cross-seed stability).  PLAN.md 3.1-3.2.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file
from torch import Tensor

from ..data.activations import XConvention
from ..models import build_model
from ..models.sparsity import check_write_budget, effective_l0, measured_writes, trace_l0
from ..positions import g_region


# ------------------------------------------------------------------ loading


def load_run(run_dir: str | Path, device: str = "cpu"):
    """Rebuild a trained model from a schema-valid ``results/<run_id>/`` dir."""
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    dictionary = run_dir / "dictionary.safetensors"
    tensors = load_file(str(dictionary))
    if "threshold" not in tensors:
        raise ValueError(f"{dictionary} is missing the required threshold tensor")
    d_model = tensors["b_dec"].shape[0]
    model = build_model(cfg["arm"], d_model=d_model, **cfg["model"])
    W_enc = tensors["W_enc"]
    with torch.no_grad():
        model.W_enc.copy_(W_enc if model.W_enc.ndim == 3 else W_enc[:, :, 0])
        model.W_dec.copy_(tensors["W_dec"].permute(0, 2, 1) if model.W_dec.ndim == 3 else tensors["W_dec"][:, 0, :])
        model.b_enc.copy_(tensors["b_enc"])
        model.b_dec.copy_(tensors["b_dec"])
        model.threshold.copy_(tensors["threshold"])
    return model.to(device).eval(), cfg


# ------------------------------------------------------------- reconstruction


def fve(x: Tensor, x_hat: Tensor) -> float:
    """Fraction of variance explained, variance taken about the mean activation."""
    resid = (x - x_hat).pow(2).sum(-1).mean()
    var = (x - x.mean(dim=(0, 1), keepdim=True)).pow(2).sum(-1).mean()
    return float(1 - resid / var)


def cos_sim(x: Tensor, x_hat: Tensor) -> float:
    return float(F.cosine_similarity(x, x_hat, dim=-1).mean())


def frac_alive(acts_sum: Tensor) -> float:
    return float((acts_sum > 0).float().mean())


def smoothness(per_token: Tensor, eps: float = 1e-8) -> float:
    """Δ_s: mean cosine similarity between adjacent per-token feature vectors.

    For Conv-SAEs the natural object is not the trace but the *per-token feature
    attribution* -- how much each atom contributes at each token -- which is
    defined for both architectures and so keeps the comparison honest (PLAN.md 3.1).
    """
    a, b = per_token[:, :-1], per_token[:, 1:]
    num = (a * b).sum(-1)
    den = a.norm(dim=-1).clamp_min(eps) * b.norm(dim=-1).clamp_min(eps)
    return float((num / den).mean())


@torch.no_grad()
def per_token_attribution(model, acts: Tensor) -> Tensor:
    """``[B, M, L]`` traces -> ``[B, L, M]`` per-token contribution magnitudes.

    Atom ``m``'s contribution at token ``t`` is ``|| sum_tau z[m,t-tau] D[m,tau] ||``.
    """
    kernels = model.kernels()  # [M, K, d]
    norms = kernels.norm(dim=-1)  # [M, K]
    b, m, ell = acts.shape
    contrib = acts.new_zeros(b, m, ell)
    kw = norms.shape[1]
    for tau in range(kw):
        contrib[:, :, tau:] += acts[:, :, : ell - tau if tau else ell] * norms[None, :, tau, None]
    return contrib.transpose(1, 2)


# ------------------------------------------------------------ downstream loss


def patch_outside_sink(hidden: Tensor, replacement: Tensor) -> Tensor:
    """Splice ``replacement`` (one vector per ``x_s``) back over ``h_{s+1}``,
    leaving the sink as it was.

    The SAE is defined on ``x_s = c * h_{s+1}`` and never sees position 0, so no
    patch may touch it -- including the zero-ablation baseline, which would
    otherwise measure the damage of destroying the sink rather than the SAE's
    reconstruction error, and inflate the denominator of ``loss_recovered``
    (#25).
    """
    if replacement.shape[1] != hidden.shape[1] - 1:
        raise ValueError(
            f"replacement has {replacement.shape[1]} positions, expected {hidden.shape[1] - 1} "
            "(one per x_s, the window minus the sink)"
        )
    return torch.cat([hidden[:, :1], replacement.to(hidden.dtype)], dim=1)


@torch.no_grad()
def loss_recovered(lm, tokenizer_ids: Tensor, layer: int, model, scale: float = 1.0) -> dict:
    """Patch the SAE reconstruction into the residual stream and measure damage.

    Returns ``ce_clean`` / ``ce_recon`` / ``ce_zero`` (zero-ablation), the
    standard ``loss_recovered`` ratio, and the KL between clean and patched
    next-token distributions.  The T-SAE paper reports no downstream metric;
    this is the cheapest way to pre-empt that reviewer question (PLAN.md 3.2).
    """
    ids = tokenizer_ids
    clean = lm(ids, output_hidden_states=True, labels=ids)
    ce_clean = float(clean.loss)
    logits_clean = clean.logits

    hidden = clean.hidden_states[layer]
    # x_s = c * h_{s+1}: the same convention the loader applies, so the model is
    # fed what it was trained on and position 0 is not its problem (#25).
    x = XConvention(scale, drop_sink=True, d_model=hidden.shape[-1],
                    context=f"loss_recovered L{layer}")(hidden.float())
    recon = model.decode(model.encode(x, use_threshold=True)) / scale

    def patched_ce(replacement: Tensor) -> tuple[float, Tensor]:
        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            new = replacement.to(h.dtype)
            return (new,) + out[1:] if isinstance(out, tuple) else new

        block = _resolve_block(lm, layer)
        h = block.register_forward_hook(hook)
        try:
            res = lm(ids, labels=ids)
        finally:
            h.remove()
        return float(res.loss), res.logits

    ce_recon, logits_recon = patched_ce(patch_outside_sink(hidden, recon))
    ce_zero, _ = patched_ce(patch_outside_sink(hidden, torch.zeros_like(hidden[:, 1:])))

    kl = float(
        F.kl_div(
            F.log_softmax(logits_recon.float(), dim=-1),
            F.log_softmax(logits_clean.float(), dim=-1),
            log_target=True,
            reduction="batchmean",
        )
        / logits_clean.shape[1]
    )
    denom = max(ce_zero - ce_clean, 1e-8)
    return {
        "ce_clean": ce_clean,
        "ce_recon": ce_recon,
        "ce_zero": ce_zero,
        "loss_recovered": 1 - (ce_recon - ce_clean) / denom,
        "kl": kl,
    }


def _resolve_block(lm, layer: int):
    """``hidden_states[layer]`` is the output of block ``layer-1``."""
    for attr in ("gpt_neox.layers", "model.layers", "transformer.h"):
        obj = lm
        for part in attr.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            return obj[layer - 1]
    raise AttributeError("could not locate transformer blocks on this model")


# -------------------------------------------------------- cross-seed stability


def dictionary_stability(kernels_a: Tensor, kernels_b: Tensor) -> float:
    """Mean max cosine similarity from A's atoms to B's (Paulo & Belrose 2025).

    Kernels are flattened over ``(K, d)``, so this compares whole motifs.
    """
    a = F.normalize(kernels_a.flatten(1), dim=1)
    b = F.normalize(kernels_b.flatten(1), dim=1)
    return float((a @ b.T).max(dim=1).values.mean())


# ------------------------------------------------------------------- driver


@torch.no_grad()
def evaluate(
    model,
    loader,
    n_batches: int = 64,
    write_target: float | None = None,
    write_tol: float = 0.1,
) -> dict:
    """Architecture-agnostic core metrics over ``n_batches`` from ``loader``.

    ``write_target`` (the baseline's 20) turns the write-budget check on: the
    measured mean ``n_s`` over ``G`` is always reported, and with a target set a
    drift beyond ``write_tol`` aborts (PLAN.md 3.3).  Entry points pass the
    target from ``accounting``; callers probing an off-budget model on purpose
    leave it ``None``.
    """
    model.eval()
    kw = getattr(model.cfg, "kernel_width", 1)
    k_max = int(getattr(model.cfg, "k_max", 8))
    acc = {"fve": 0.0, "cos_sim": 0.0, "smoothness": 0.0, "trace_l0": 0.0,
           "effective_l0": 0.0, "measured_writes_mean": 0.0}
    alive = None
    it = iter(loader)
    for _ in range(n_batches):
        x = next(it).float()
        acts = model.encode(x, use_threshold=True)
        x_hat = model.decode(acts)
        # Every reconstruction metric is read off G -- the same positions for
        # every arm and every K, including K=1 (PLAN.md 3.3, #26).
        g = g_region(x.shape[1], k_max)
        acc["fve"] += fve(x[:, g], x_hat[:, g])
        acc["cos_sim"] += cos_sim(x[:, g], x_hat[:, g])
        acc["smoothness"] += smoothness(per_token_attribution(model, acts)[:, g])
        acc["trace_l0"] += float(trace_l0(acts))
        acc["effective_l0"] += float(effective_l0(acts, kw))
        acc["measured_writes_mean"] += measured_writes(acts, kw, k_max)[0]
        fired = (acts != 0).float().sum(dim=(0, 2))
        alive = fired if alive is None else alive + fired
    out = {k: v / n_batches for k, v in acc.items()}
    out["frac_alive"] = frac_alive(alive)
    # Which positions the numbers above were measured on, recorded next to them.
    out["burn_in"] = g.start
    out["n_positions_G"] = len(range(x.shape[1])[g])
    if write_target is not None:
        check_write_budget(out["measured_writes_mean"], write_target, write_tol, context="eval")
    return out


def write_metrics(run_dir: str | Path, metrics: dict) -> None:
    """Merge into ``metrics.json`` -- the flat ``{metric: value}`` contract."""
    path = Path(run_dir) / "metrics.json"
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing.update(metrics)
    path.write_text(json.dumps(existing, indent=2))
