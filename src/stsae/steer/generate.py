"""Deterministic generation under a Stage 2 injection (PLAN.md 3.2)."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import torch

from stsae.steer.inject import InjectionSpec, injection_hook


@torch.inference_mode()
def generate_completions(
    model,
    tokenizer,
    prompts: str | Sequence[str],
    spec: InjectionSpec | None,
    *,
    behavior: str,
    arm: str | int,
    seed: int,
    alpha: float | None = None,
    output_dir: str | Path = "results/stage2/completions",
    max_new_tokens: int = 48,
    generation_kwargs: dict | None = None,
    prompt_indices: Sequence[int] | None = None,
    model_name: str | None = None,
    model_revision: str | None = None,
) -> list[dict]:
    """Generate seeded completions and persist them under behavior/arm/alpha."""
    if not behavior or Path(behavior).name != behavior or behavior in {".", ".."}:
        raise ValueError("behavior must be a nonempty path component")
    arm = str(arm)
    if not arm or Path(arm).name != arm or arm in {".", ".."}:
        raise ValueError("arm must be a nonempty path component")
    if isinstance(prompts, str):
        prompts = [prompts]
    if not prompts or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("prompts must contain nonempty strings")
    if prompt_indices is None:
        prompt_indices = range(len(prompts))
    if (
        len(prompt_indices) != len(prompts)
        or any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            for index in prompt_indices
        )
        or len(set(prompt_indices)) != len(prompt_indices)
    ):
        raise ValueError("prompt_indices must be unique nonnegative integers, one per prompt")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if (model_name is None) != (model_revision is None):
        raise ValueError("model_name and model_revision must be provided together")
    if model_name is not None and (
        not isinstance(model_name, str)
        or not model_name.strip()
        or not isinstance(model_revision, str)
        or not model_revision.strip()
    ):
        raise ValueError("model_name and model_revision must be nonempty")

    alpha = spec.alpha if alpha is None and spec is not None else (0.0 if alpha is None else float(alpha))
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if spec is not None and alpha != spec.alpha:
        raise ValueError("alpha must match the injection spec")
    if spec is None and alpha != 0:
        raise ValueError("positive alpha requires an injection spec")

    kwargs = {"max_new_tokens": max_new_tokens, "do_sample": True}
    kwargs.update(generation_kwargs or {})
    token_budget = kwargs["max_new_tokens"]
    if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 1:
        raise ValueError("max_new_tokens must be positive")

    device = getattr(model, "device", torch.device("cpu"))
    device = torch.device(device)
    cuda_devices = list(range(torch.cuda.device_count()))
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()

    records = []
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            for prompt_index, prompt in zip(prompt_indices, prompts):
                # Stable prompt IDs keep sampling independent of batching or
                # span-position groups while preserving matched randomness.
                torch.manual_seed(seed + prompt_index)
                encoded = tokenizer(prompt, return_tensors="pt")
                input_ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
                if hasattr(encoded, "to"):
                    encoded = encoded.to(device)
                else:
                    encoded = {
                        key: value.to(device) if hasattr(value, "to") else value
                        for key, value in encoded.items()
                    }
                    input_ids = encoded["input_ids"]
                sequence_length = input_ids.shape[-1] + token_budget
                context = injection_hook(model, spec, sequence_length) if spec is not None else nullcontext()
                with context:
                    output_ids = model.generate(**encoded, **kwargs)
                new_ids = output_ids[0, input_ids.shape[-1] :].tolist()
                record = {
                    "behavior": behavior,
                    "arm": arm,
                    "alpha": alpha,
                    "seed": int(seed),
                    "prompt_index": prompt_index,
                    "prompt": prompt,
                    "prompt_token_ids": input_ids[0].tolist(),
                    "completion": tokenizer.decode(new_ids, skip_special_tokens=True),
                    "completion_token_ids": new_ids,
                }
                if model_name is not None:
                    record["model_name"] = model_name
                    record["model_revision"] = model_revision
                records.append(record)
    finally:
        if hasattr(model, "train"):
            model.train(was_training)

    path = Path(output_dir) / behavior / arm / f"{alpha}.jsonl"
    _write_records(path, records)
    return records


def _write_records(path: Path, records: list[dict]) -> None:
    """Replace rows for the same seed/prompt while preserving other seeds."""
    existing = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            existing[(row["seed"], row["prompt_index"])] = row
    existing.update({(row["seed"], row["prompt_index"]): row for row in records})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for _key, row in sorted(existing.items())
        )
    )
