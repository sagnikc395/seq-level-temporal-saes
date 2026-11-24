"""H3 regeneration profile after first-slice-only injection (PLAN.md 3.2)."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from stsae.data.behaviors import validate
from stsae.steer.arms import build_schedule
from stsae.steer.inject import InjectionSpec, injection_hook


def random_direction_null(changes: Tensor, seed: int = 0) -> Tensor:
    """Return per-example cosines against random unit directions."""
    if changes.ndim != 3 or not all(changes.shape):
        raise ValueError("changes must have shape [N, K, d] with nonempty axes")
    if not torch.isfinite(changes).all():
        raise ValueError("changes must contain only finite values")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    generator = torch.Generator().manual_seed(seed)
    random = torch.randn(changes.shape, generator=generator)
    random = F.normalize(random, dim=-1).to(changes.device)
    return F.cosine_similarity(changes.float(), random, dim=-1)


def _bootstrap_interval(values: Tensor, n_bootstrap: int, seed: int) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randint(values.shape[0], (n_bootstrap, values.shape[0]), generator=generator)
    samples = values[indices].mean(dim=1)
    bounds = torch.quantile(samples, torch.tensor([0.025, 0.975]), dim=0)
    return bounds[0], bounds[1]


@torch.inference_mode()
def regeneration_profile(
    behavior: str,
    layer: int,
    K: int,
    alpha: float,
    model,
    examples: Sequence[dict],
    window_direction: Tensor,
    seed: int = 0,
    n_bootstrap: int = 2000,
) -> list[dict]:
    """Measure H3 on held-out examples with the same teacher-forced tokens.

    ``window_direction`` is estimated on the fit split in the same residual
    space as the final hidden state. ``examples`` must be held-out behavior
    records, so clean and steered runs use identical token sequences without
    conditioning on generated continuations. The hook injects at ``layer``;
    changes are measured after subsequent attention blocks.
    """
    if not behavior:
        raise ValueError("behavior must be nonempty")
    if isinstance(layer, bool) or not isinstance(layer, int) or layer < 1:
        raise ValueError("layer must be a positive integer")
    if isinstance(K, bool) or not isinstance(K, int) or K < 1:
        raise ValueError("K must be a positive integer")
    if isinstance(alpha, bool) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 100:
        raise ValueError("n_bootstrap must be an integer of at least 100")
    if len(examples) < 2:
        raise ValueError("at least two held-out examples are required for confidence intervals")
    if (
        window_direction.ndim != 2
        or window_direction.shape[0] != K
        or window_direction.shape[1] == 0
        or not window_direction.is_floating_point()
        or not torch.isfinite(window_direction).all()
        or (window_direction.norm(dim=-1) == 0).any()
    ):
        raise ValueError("window_direction must have shape [K, d] with finite nonzero rows")

    device = getattr(model, "device", None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except (AttributeError, StopIteration):
            device = torch.device("cpu")
    device = torch.device(device)
    direction = window_direction.to(device=device, dtype=torch.float32)
    schedule = build_schedule("first_slice", alpha=alpha, K=K, W=direction)
    deltas = []
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    try:
        for raw_example in examples:
            example = validate(raw_example)
            tokens = example["token_ids"]
            start = example["span"][0]
            if start + K > len(tokens):
                raise ValueError(
                    "held-out example does not contain K tokens from its behavior span"
                )
            input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
            clean = model(input_ids, output_hidden_states=True).hidden_states[-1]
            spec = InjectionSpec(layer=layer, start=start, schedule=schedule, alpha=alpha)
            with injection_hook(model, spec, sequence_length=len(tokens)):
                steered = model(input_ids, output_hidden_states=True).hidden_states[-1]
            if clean.ndim != 3 or steered.shape != clean.shape:
                raise ValueError(
                    "model hidden states must have matching [batch, sequence, d] shapes"
                )
            if clean.shape[-1] != direction.shape[-1]:
                raise ValueError("window_direction width does not match model hidden states")
            deltas.append(
                steered[0, start : start + K].float()
                - clean[0, start : start + K].float()
            )
    finally:
        if hasattr(model, "train"):
            model.train(was_training)

    changes = torch.stack(deltas)
    observed = F.cosine_similarity(changes, direction.unsqueeze(0), dim=-1).cpu()
    null = random_direction_null(changes.cpu(), seed=seed).cpu()
    ci_lo, ci_hi = _bootstrap_interval(observed, n_bootstrap, seed + 1)
    null_lo, null_hi = _bootstrap_interval(null, n_bootstrap, seed + 2)
    if (null_lo > 0).any() or (null_hi < 0).any():
        raise ValueError("random-direction null excludes zero; check clean/steered token pairing")

    return [
        {
            "tau": tau,
            "R_tau": float(observed[:, tau].mean()),
            "ci_lo": float(ci_lo[tau]),
            "ci_hi": float(ci_hi[tau]),
            "null_lo": float(null_lo[tau]),
            "null_hi": float(null_hi[tau]),
            "behavior": behavior,
            "seed": seed,
        }
        for tau in range(K)
    ]


def write_regeneration_results(
    rows: Sequence[dict],
    git_sha: str,
    path: str | Path = "results/stage2/regeneration.csv",
) -> Path:
    """Replace matching ``(behavior, seed, tau)`` rows in the frozen CSV."""
    if not rows:
        raise ValueError("at least one regeneration row is required")
    if not git_sha:
        raise ValueError("git_sha is required for Stage 2 result rows")
    path = Path(path)
    fields = ["tau", "R_tau", "ci_lo", "ci_hi", "null_lo", "null_hi", "behavior", "seed", "git_sha"]
    existing = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as csv_file:
            existing = {
                (row["behavior"], row["seed"], row["tau"]): row
                for row in csv.DictReader(csv_file)
            }
    replaced_profiles = {(str(row["behavior"]), str(row["seed"])) for row in rows}
    existing = {
        key: row for key, row in existing.items() if key[:2] not in replaced_profiles
    }
    for row in rows:
        key = (str(row["behavior"]), str(row["seed"]), str(row["tau"]))
        existing[key] = {field: row.get(field, "") for field in fields}
        existing[key]["git_sha"] = git_sha
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            sorted(
                existing.values(),
                key=lambda row: (row["behavior"], int(row["seed"]), int(row["tau"])),
            )
        )
    return path
