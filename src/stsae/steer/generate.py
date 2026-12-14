"""Deterministic generation under a Stage 2 injection (PLAN.md 3.2)."""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Sequence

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
    prompt_token_ids: Sequence[Sequence[int]] | None = None,
    resume: bool = False,
    cache_namespace: str | None = None,
    checkpoint: Callable[[], None] | None = None,
    model_name: str | None = None,
    model_revision: str | None = None,
) -> list[dict]:
    """Generate seeded completions and persist them under behavior/arm/alpha.

    If supplied, ``prompt_token_ids`` are used as model inputs while ``prompts``
    remain the readable source text recorded with each completion.
    """
    if not behavior or Path(behavior).name != behavior or behavior in {".", ".."}:
        raise ValueError("behavior must be a nonempty path component")
    arm = str(arm)
    if not arm or Path(arm).name != arm or arm in {".", ".."}:
        raise ValueError("arm must be a nonempty path component")
    if isinstance(prompts, str):
        prompts = [prompts]
    if not prompts or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("prompts must contain nonempty strings")
    if not isinstance(resume, bool):
        raise ValueError("resume must be a boolean")
    if cache_namespace is not None and (
        not isinstance(cache_namespace, str) or not cache_namespace.strip()
    ):
        raise ValueError("cache_namespace must be a nonempty string when provided")
    if checkpoint is not None and not callable(checkpoint):
        raise ValueError("checkpoint must be callable when provided")
    if prompt_token_ids is not None and (
        isinstance(prompt_token_ids, (str, bytes))
        or not isinstance(prompt_token_ids, Sequence)
        or len(prompt_token_ids) != len(prompts)
        or any(
            not isinstance(ids, Sequence)
            or isinstance(ids, (str, bytes))
            or not ids
            or any(
                isinstance(token_id, bool)
                or not isinstance(token_id, int)
                or token_id < 0
                for token_id in ids
            )
            for ids in prompt_token_ids
        )
    ):
        raise ValueError(
            "prompt_token_ids must contain nonempty nonnegative integer IDs, "
            "one sequence per prompt"
        )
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
    generation_config_sha256 = hashlib.sha256(
        json.dumps(kwargs, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()
    path = Path(output_dir) / behavior / arm / f"{alpha}.jsonl"
    cached_rows = {}
    if resume and path.exists():
        cached_rows = _read_records(path)

    device = getattr(model, "device", torch.device("cpu"))
    device = torch.device(device)
    cuda_devices = list(range(torch.cuda.device_count()))
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()

    records = []
    generated_since_write = 0
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            for prompt_position, (prompt_index, prompt) in enumerate(
                zip(prompt_indices, prompts)
            ):
                if prompt_token_ids is None:
                    encoded = tokenizer(prompt, return_tensors="pt")
                    input_ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
                else:
                    input_ids = torch.tensor(
                        [prompt_token_ids[prompt_position]], dtype=torch.long,
                    )
                    encoded = {
                        "input_ids": input_ids,
                        "attention_mask": torch.ones_like(input_ids),
                    }
                cached = cached_rows.get((seed, prompt_index))
                current_prompt_ids = input_ids[0].tolist()
                if resume and cached is not None and _cached_generation_matches(
                    cached,
                    behavior=behavior,
                    arm=arm,
                    alpha=alpha,
                    seed=seed,
                    prompt_index=prompt_index,
                    prompt=prompt,
                    prompt_token_ids=current_prompt_ids,
                    model_name=model_name,
                    model_revision=model_revision,
                    generation_config_sha256=generation_config_sha256,
                    cache_namespace=cache_namespace,
                ):
                    records.append(cached)
                    continue

                # Stable prompt IDs keep sampling independent of batching or
                # span-position groups while preserving matched randomness.
                torch.manual_seed(seed + prompt_index)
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
                    "generation_config_sha256": generation_config_sha256,
                }
                if cache_namespace is not None:
                    record["cache_namespace"] = cache_namespace
                if model_name is not None:
                    record["model_name"] = model_name
                    record["model_revision"] = model_revision
                records.append(record)
                generated_since_write += 1
                if generated_since_write >= 16:
                    _write_records(path, records)
                    generated_since_write = 0
                    if checkpoint is not None:
                        checkpoint()
    finally:
        if hasattr(model, "train"):
            model.train(was_training)

    _write_records(path, records)
    return records


def _cached_generation_matches(
    record: dict,
    *,
    behavior: str,
    arm: str,
    alpha: float,
    seed: int,
    prompt_index: int,
    prompt: str,
    prompt_token_ids: list[int],
    model_name: str | None,
    model_revision: str | None,
    generation_config_sha256: str,
    cache_namespace: str | None,
) -> bool:
    expected = {
        "behavior": behavior,
        "arm": arm,
        "alpha": alpha,
        "seed": seed,
        "prompt_index": prompt_index,
        "prompt": prompt,
        "prompt_token_ids": prompt_token_ids,
        "model_name": model_name,
        "model_revision": model_revision,
    }
    return (
        all(record.get(key) == value for key, value in expected.items())
        and isinstance(record.get("completion"), str)
        and isinstance(record.get("completion_token_ids"), list)
        and record.get("generation_config_sha256", generation_config_sha256)
        == generation_config_sha256
        and record.get("cache_namespace", cache_namespace) == cache_namespace
    )


def _write_records(path: Path, records: list[dict]) -> None:
    """Replace rows for the same seed/prompt while preserving other seeds."""
    existing = _read_records(path)
    existing.update({(row["seed"], row["prompt_index"]): row for row in records})
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for _key, row in sorted(existing.items())
        )
    )
    temporary_path.replace(path)


def _read_records(path: Path) -> dict[tuple[int, int], dict]:
    rows = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and "seed" in row and "prompt_index" in row:
                rows[(row["seed"], row["prompt_index"])] = row
    return rows
