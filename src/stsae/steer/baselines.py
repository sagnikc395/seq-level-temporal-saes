"""Arm 6: token-local T-SAE and Persistent-SAE feature directions (PLAN.md 3.2)."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor


def load_baseline_dictionary(
    checkpoint: str | Path, *, target_layer: int, d_model: int
) -> Tensor:
    """Load decoder directions from a layer-tagged ``dictionary.safetensors``."""
    if isinstance(target_layer, bool) or not isinstance(target_layer, int) or target_layer < 1:
        raise ValueError("target_layer must be a positive integer")
    if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model < 1:
        raise ValueError("d_model must be a positive integer")

    with safe_open(str(checkpoint), framework="pt", device="cpu") as tensors:
        metadata = tensors.metadata() or {}
        try:
            checkpoint_layer = int(metadata["layer"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("baseline checkpoint metadata must include its layer") from exc
        if checkpoint_layer != target_layer:
            raise ValueError(
                f"baseline checkpoint layer {checkpoint_layer} does not match target layer {target_layer}"
            )
        if "W_dec" not in tensors.keys():
            raise ValueError("baseline checkpoint must contain W_dec")
        directions = tensors.get_tensor("W_dec")

    if directions.ndim == 3 and directions.shape[1] == 1:
        directions = directions[:, 0, :]
    if directions.ndim != 2 or not directions.shape[0] or not directions.shape[1]:
        raise ValueError("baseline W_dec must have shape [M, d] or [M, 1, d]")
    if directions.shape[1] != d_model:
        raise ValueError(
            f"baseline dictionary width {directions.shape[1]} does not match target d_model {d_model}"
        )
    if not directions.is_floating_point() or not torch.isfinite(directions).all():
        raise ValueError("baseline W_dec must contain finite floating-point directions")
    return directions


def select_feature(activations: Tensor, labels: Tensor, *, split: str) -> int:
    """Select the largest positive-minus-negative mean feature on validation data.

    ``torch.argmax`` makes ties resolve to the lowest feature index. The test
    split is reserved for final evaluation and is never a valid selection split.
    """
    if split != "validation":
        raise ValueError("baseline feature selection requires the held-out validation split")
    if activations.ndim != 2 or not activations.shape[0] or not activations.shape[1]:
        raise ValueError("activations must have shape [N, M] with nonempty N and M")
    if not activations.is_floating_point() or not torch.isfinite(activations).all():
        raise ValueError("activations must contain finite floating-point values")
    labels = torch.as_tensor(labels, device=activations.device, dtype=torch.bool)
    if labels.ndim != 1 or labels.shape[0] != activations.shape[0]:
        raise ValueError("labels must have one value per activation row")
    positive, negative = labels, ~labels
    if not positive.any() or not negative.any():
        raise ValueError("feature selection requires positive and negative validation examples")
    contrast = activations[positive].mean(0) - activations[negative].mean(0)
    return int(contrast.argmax())


