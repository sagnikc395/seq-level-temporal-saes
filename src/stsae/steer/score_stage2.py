"""Score saved Stage 2 completions without rerunning the generator."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Callable

from stsae.data._hashing import compute_file_sha256
from stsae.data.behaviors import read_jsonl
from stsae.steer.judge import JUDGE_ID, check_judge_staged, score_many
from stsae.steer.run_stage2 import (
    RECORD_TO_MANIFEST_BEHAVIOR,
    _filter_stage2_records,
    _git_sha,
    _write_rows,
)
from stsae.steer.sweep import sweep_alpha


def _validate_completion_coverage(
    completion_paths: list[Path],
    behavior: str,
    model_name: str,
    model_revision: str,
    test_records: list[dict],
    seeds: tuple[int, ...],
) -> None:
    sweeps = set()
    seen = set()
    coverage = {}
    observed_model = None
    for path in completion_paths:
        try:
            path_arm = int(path.parent.name)
            path_alpha = float(path.stem)
        except ValueError as exc:
            raise ValueError(f"unexpected Stage 2 completion path: {path}") from exc
        if not math.isfinite(path_alpha) or path_alpha < 0:
            raise ValueError(f"invalid alpha in Stage 2 completion path: {path}")
        sweeps.add((path_arm, path_alpha))
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                generated = json.loads(line)
                if generated.get("behavior") != behavior:
                    raise ValueError(f"completion behavior does not match {behavior!r}")
                generated_model = generated.get("model_name")
                generated_revision = generated.get("model_revision")
                if not isinstance(generated_model, str) or not generated_model.strip():
                    raise ValueError("completion model name must be present")
                if not isinstance(generated_revision, str) or re.fullmatch(
                    r"[0-9a-fA-F]{40}", generated_revision,
                ) is None:
                    raise ValueError("completion model revision must be a pinned 40-character SHA")
                if model_name is not None and generated_model != model_name:
                    raise ValueError("completion model name does not match the manifest")
                if model_revision is not None and generated_revision != model_revision:
                    raise ValueError("completion model revision does not match the manifest")
                identity = (generated_model, generated_revision)
                if observed_model is not None and identity != observed_model:
                    raise ValueError("completion files contain more than one generation model")
                observed_model = identity
                seed = generated.get("seed")
                if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                    raise ValueError("completion seed must be a nonnegative integer")
                if seed not in seeds:
                    continue
                prompt_index = generated.get("prompt_index")
                if (
                    isinstance(prompt_index, bool)
                    or not isinstance(prompt_index, int)
                    or prompt_index < 0
                ):
                    raise ValueError("completion prompt_index must be a nonnegative integer")
                if prompt_index >= len(test_records):
                    raise ValueError(
                        f"completion prompt_index {prompt_index} is outside the "
                        f"{len(test_records)} frozen test records"
                    )
                source = test_records[prompt_index]
                if generated.get("prompt_token_ids") != source["token_ids"]:
                    raise ValueError(
                        "generated prompt token_ids do not match behavior record token_ids"
                    )
                try:
                    arm = int(generated["arm"])
                    alpha = float(generated.get("alpha", 0.0))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("completion arm and alpha must be numeric") from exc
                if not math.isfinite(alpha) or alpha < 0:
                    raise ValueError("completion alpha must be finite and nonnegative")
                if arm != path_arm or alpha != path_alpha:
                    raise ValueError(f"completion metadata does not match its path: {path}")
                key = (arm, alpha, seed, prompt_index)
                if key in seen:
                    raise ValueError(f"duplicate Stage 2 completion row: {key}")
                seen.add(key)
                coverage.setdefault((arm, alpha, seed), set()).add(prompt_index)

    required_arms = {1, 2, 3, 4, 5, 8}
    actual_arms = {arm for arm, _alpha in sweeps}
    missing_arms = required_arms - actual_arms
    unsupported_arms = actual_arms - required_arms - {6}
    if missing_arms or unsupported_arms:
        raise ValueError(
            "completion files must include Stage 2 arms 1, 2, 3, 4, 5, and 8; "
            f"missing={sorted(missing_arms)}, unsupported={sorted(unsupported_arms)}"
        )
    prompting_alphas = {alpha for arm, alpha in sweeps if arm == 8}
    if prompting_alphas != {0.0}:
        raise ValueError(f"prompting arm 8 must use alpha=0.0, found {sorted(prompting_alphas)}")
    expected_alphas = {alpha for arm, alpha in sweeps if arm == 1}
    if len(expected_alphas) < 2 or 0.0 not in expected_alphas:
        raise ValueError("injection arms require a shared alpha grid with at least two values including 0.0")
    for arm in sorted(actual_arms - {8}):
        arm_alphas = {alpha for candidate_arm, alpha in sweeps if candidate_arm == arm}
        if arm_alphas != expected_alphas:
            raise ValueError(
                f"arm {arm} alpha grid {sorted(arm_alphas)} differs from arm 1's "
                f"{sorted(expected_alphas)}"
            )

    expected_prompts = set(range(len(test_records)))
    for arm, alpha in sorted(sweeps):
        for seed in seeds:
            actual_prompts = coverage.get((arm, alpha, seed), set())
            if actual_prompts != expected_prompts:
                missing = len(expected_prompts - actual_prompts)
                extra = len(actual_prompts - expected_prompts)
                raise ValueError(
                    f"incomplete completion coverage for arm={arm}, alpha={alpha}, "
                    f"seed={seed}: missing {missing} test prompts, extra {extra}"
                )


def score_stage2_completions(
    records_path: str | Path,
    manifest_path: str | Path | None,
    completion_dir: str | Path,
    output_dir: str | Path,
    *,
    layer: int = 8,
    K: int = 4,
    seeds: tuple[int, ...] = (0, 1, 2),
    batch_size: int = 32,
    n_bootstrap: int = 10_000,
    cache_db: str | Path | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> tuple[list[dict], int]:
    """Judge saved test completions in batches and rebuild ``arms.csv``.

    This follows Stage 2's frozen record filtering and prompt-index mapping.
    Activation values are not needed to judge saved completions. The manifest
    is optional; when supplied, it adds checks for the dataset, model, and hook.
    A legacy ``.npy`` path is resolved to its sibling manifest without opening
    the array.
    """
    if isinstance(layer, bool) or not isinstance(layer, int) or layer < 1:
        raise ValueError("layer must be a positive integer")
    if isinstance(K, bool) or not isinstance(K, int) or K != 4:
        raise ValueError("the frozen Stage 2 result schema requires K=4")
    if not seeds or len(set(seeds)) != len(seeds) or any(
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
        for seed in seeds
    ):
        raise ValueError("seeds must contain unique nonnegative integers")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 10_000:
        raise ValueError("n_bootstrap must be an integer of at least 10000")
    if checkpoint is not None and not callable(checkpoint):
        raise ValueError("checkpoint must be callable when provided")

    records_path = Path(records_path)
    if manifest_path is not None:
        manifest_path = Path(manifest_path)
        if manifest_path.suffix == ".npy":
            manifest_path = manifest_path.parent / "manifest.json"
    completion_dir = Path(completion_dir)
    output_dir = Path(output_dir)
    records = read_jsonl(records_path)
    if not records:
        raise ValueError("Stage 2 requires at least one behavior record")
    if any(row.get("synthetic", False) for row in records):
        raise ValueError("synthetic behavior records are test-only and cannot run Stage 2")
    behavior = records[0]["behavior"]
    if any(row["behavior"] != behavior for row in records):
        raise ValueError("one scoring run handles exactly one behavior")

    model_name = model_revision = None
    if manifest_path is not None:
        if not manifest_path.exists():
            raise FileNotFoundError(f"activation manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("input_sha256") != compute_file_sha256(records_path):
            raise ValueError("activation manifest was built from a different behavior file")
        expected_behavior = RECORD_TO_MANIFEST_BEHAVIOR.get(behavior, behavior)
        if manifest.get("behavior") != expected_behavior:
            raise ValueError(
                f"activation manifest behavior {manifest.get('behavior')!r} does not match "
                f"records behavior {behavior!r}"
            )
        model_name = manifest.get("model_name")
        model_revision = manifest.get("model_revision")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("activation manifest must record the model name")
        if not isinstance(model_revision, str) or re.fullmatch(r"[0-9a-fA-F]{40}", model_revision) is None:
            raise ValueError("activation manifest must record a pinned model revision")
        if manifest.get("N") != len(records):
            raise ValueError("activation manifest record count does not match behavior data")
        if layer + 1 not in manifest.get("hooks", []):
            raise ValueError(f"activation manifest does not contain hidden_states hook {layer + 1}")

    token_lengths = set()
    for row in records:
        token_ids = row.get("token_ids")
        if not isinstance(token_ids, list) or not token_ids:
            raise ValueError("every Stage 2 record must contain nonempty token_ids")
        token_lengths.add(len(token_ids))
    if len(token_lengths) != 1:
        raise ValueError("Stage 2 records must have a consistent token_ids length")
    activation_length = token_lengths.pop()
    records, _record_indices = _filter_stage2_records(records, activation_length, K)
    if any(row.get("split") not in {"fit", "select", "test"} for row in records):
        raise ValueError("every Stage 2 record must have a fit, select, or test split")
    document_splits = {}
    for row in records:
        previous = document_splits.setdefault(row["doc_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"document {row['doc_id']!r} appears in multiple data splits")
    test_records = [row for row in records if row.get("split") == "test"]
    if not test_records or not any(row.get("split") == "fit" for row in records) or not any(
        row.get("split") == "select" for row in records
    ):
        raise ValueError("Stage 2 requires nonempty fit, select, and test splits")
    if not completion_dir.is_dir():
        raise FileNotFoundError(f"completion directory not found: {completion_dir}")

    behavior_dir = completion_dir / behavior
    completion_paths = sorted(behavior_dir.glob("*/*.jsonl"))
    if not completion_paths:
        raise FileNotFoundError(f"no completion JSONL files found under {behavior_dir}")
    _validate_completion_coverage(
        completion_paths, behavior, model_name, model_revision, test_records, seeds,
    )
    check_judge_staged()

    judge_cache = output_dir / "judge-cache"
    scored_dir = output_dir / "scored-completions" / behavior
    scored_records = []
    total_scored = 0

    for completion_path in completion_paths:
        rows_before_file = total_scored
        try:
            path_arm = int(completion_path.parent.name)
            path_alpha = float(completion_path.stem)
        except ValueError as exc:
            raise ValueError(f"unexpected Stage 2 completion path: {completion_path}") from exc
        scored_path = scored_dir / completion_path.relative_to(behavior_dir)
        scored_path = scored_path.with_name(f"{scored_path.stem}.scored.jsonl")
        scored_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = scored_path.with_suffix(scored_path.suffix + ".tmp")
        with completion_path.open(encoding="utf-8") as source_stream, temporary_path.open(
            "w", encoding="utf-8",
        ) as output_stream:
            batch_rows = []

            def flush_batch() -> None:
                nonlocal total_scored
                if not batch_rows:
                    return
                judge_inputs = []
                source_rows = []
                generated_rows = []
                for generated in batch_rows:
                    if generated.get("behavior") != behavior:
                        raise ValueError(f"completion behavior does not match {behavior!r}")
                    if model_name is not None and generated.get("model_name") != model_name:
                        raise ValueError("completion model name does not match the manifest")
                    if model_revision is not None and generated.get("model_revision") != model_revision:
                        raise ValueError("completion model revision does not match the manifest")
                    seed = generated.get("seed")
                    prompt_index = generated.get("prompt_index")
                    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                        raise ValueError("completion seed must be a nonnegative integer")
                    if seed not in seeds:
                        continue
                    if isinstance(prompt_index, bool) or not isinstance(prompt_index, int) or prompt_index < 0:
                        raise ValueError("completion prompt_index must be a nonnegative integer")
                    if prompt_index >= len(test_records):
                        raise ValueError(
                            f"completion prompt_index {prompt_index} is outside the "
                            f"{len(test_records)} frozen test records"
                        )
                    source = test_records[prompt_index]
                    if generated.get("prompt_token_ids") != source["token_ids"]:
                        raise ValueError(
                            "generated prompt token_ids do not match behavior record token_ids"
                        )
                    arm = int(generated["arm"])
                    alpha = float(generated.get("alpha", 0.0))
                    if not math.isfinite(alpha) or alpha < 0:
                        raise ValueError("completion alpha must be finite and nonnegative")
                    if arm != path_arm or alpha != path_alpha:
                        raise ValueError(f"completion metadata does not match its path: {completion_path}")
                    judge_inputs.append({
                        **source,
                        **generated,
                        "K": K,
                        "judge_id": JUDGE_ID,
                        "n_candidates": "",
                    })
                    source_rows.append(source)
                    generated_rows.append(generated)

                if not judge_inputs:
                    batch_rows.clear()
                    return
                try:
                    results = score_many(
                        judge_inputs,
                        cache_dir=judge_cache,
                        batch_size=batch_size,
                        cache_db=cache_db,
                    )
                except Exception:
                    if checkpoint is not None:
                        checkpoint()
                    raise
                if checkpoint is not None:
                    checkpoint()
                for source, generated, result in zip(source_rows, generated_rows, results):
                    if "judge_error" in result:
                        raise RuntimeError(
                            "judge failed after retries for "
                            f"arm={generated['arm']}, alpha={generated.get('alpha', 0.0)}, "
                            f"seed={generated['seed']}, prompt_index={generated['prompt_index']}: "
                            f"{result['judge_error']}"
                        )
                    output_stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    scored_records.append({
                        "behavior": behavior,
                        "span": source["span"],
                        "label": source["label"],
                        "arm": int(generated["arm"]),
                        "K": K,
                        "alpha": float(generated.get("alpha", 0.0)),
                        "seed": generated["seed"],
                        "doc_id": source["doc_id"],
                        "prompt_index": generated["prompt_index"],
                        "success": result["success"],
                        "fluency": result["fluency"],
                        "judge_id": result["judge_id"],
                        "n_candidates": "",
                    })
                    total_scored += 1
                batch_rows.clear()

            for line in source_stream:
                if not line.strip():
                    continue
                generated = json.loads(line)
                if generated.get("seed") not in seeds:
                    continue
                batch_rows.append(generated)
                if len(batch_rows) >= batch_size:
                    flush_batch()
            flush_batch()
        temporary_path.replace(scored_path)
        print(
            f"[stage2-judge] scored {total_scored - rows_before_file:,} rows from "
            f"{completion_path.relative_to(behavior_dir)}",
            flush=True,
        )
        if checkpoint is not None:
            checkpoint()

    if not scored_records:
        raise ValueError("no completions matched the requested seeds and test prompts")
    git_sha = _git_sha()
    existing_arms = output_dir / "arms.csv"
    if git_sha == "unknown" and existing_arms.exists():
        with existing_arms.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("behavior") == behavior and row.get("git_sha") not in {None, "", "unknown"}:
                    git_sha = row["git_sha"]
                    break
    arms_rows = sweep_alpha(scored_records, n_bootstrap=n_bootstrap, git_sha=git_sha)
    _write_rows(
        output_dir / "arms.csv",
        arms_rows,
        ("behavior", "arm", "K", "alpha", "seed"),
    )
    return arms_rows, total_scored


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score saved Stage 2 completions and rebuild the arms table",
    )
    parser.add_argument("--records", type=Path, required=True)
    metadata_group = parser.add_mutually_exclusive_group()
    metadata_group.add_argument(
        "--manifest", type=Path,
        help="optional activation manifest for dataset/model provenance checks",
    )
    metadata_group.add_argument(
        "--activations", type=Path,
        help="legacy path used only to find its sibling manifest (array is not opened)",
    )
    parser.add_argument("--completions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=8)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--judge-cache-db", type=Path)
    args = parser.parse_args()
    cache_db = args.judge_cache_db or args.output / "judge-cache.sqlite"

    arms_rows, judged_rows = score_stage2_completions(
        args.records,
        args.manifest or args.activations,
        args.completions,
        args.output,
        layer=args.layer,
        K=args.k,
        seeds=tuple(args.seeds),
        batch_size=args.batch_size,
        n_bootstrap=args.n_bootstrap,
        cache_db=cache_db,
    )
    print(
        f"Judged {judged_rows:,} completion rows across {len(arms_rows)} "
        "arm/alpha/seed rows."
    )
    print(f"Updated {args.output / 'arms.csv'}")


if __name__ == "__main__":
    main()
