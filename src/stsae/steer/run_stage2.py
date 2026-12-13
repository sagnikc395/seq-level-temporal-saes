"""Run Stage 2 from frozen behavior records and extracted hidden states."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import torch

from stsae.config import ARMS
from stsae.data.behaviors import filter_spans_in_G, read_jsonl
from stsae.data._hashing import compute_file_sha256
from stsae.eval.core import load_run
from stsae.steer.arms import build_schedule
from stsae.steer.baselines import select_feature
from stsae.steer.directions import diff_in_means_single, diff_in_means_window
from stsae.steer.generate import generate_completions
from stsae.steer.inject import InjectionSpec
from stsae.steer.judge import JUDGE_ID, check_judge_staged, score
from stsae.steer.regeneration import regeneration_profile, write_regeneration_results
from stsae.steer.sweep import sweep_alpha


def _write_rows(path: Path, rows: list[dict], key_fields: tuple[str, ...]) -> None:
    if not rows:
        raise ValueError("Stage 2 produced no result rows")
    current = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            current = {
                tuple(row[key] for key in key_fields): row
                for row in csv.DictReader(stream)
            }
    scope = (str(rows[0]["behavior"]), str(rows[0]["K"]))
    current = {
        key: row for key, row in current.items()
        if (row["behavior"], row["K"]) != scope
    }
    for row in rows:
        current[tuple(str(row[key]) for key in key_fields)] = {
            key: row.get(key, "") for key in rows[0]
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(current.values())


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _validate_run_settings(
    records: list[dict], layer: int, K: int, alphas: tuple[float, ...], h3_alpha: float,
    seeds: tuple[int, ...], n_bootstrap: int,
) -> None:
    if not records:
        raise ValueError("Stage 2 requires at least one behavior record")
    if isinstance(layer, bool) or not isinstance(layer, int) or layer < 1:
        raise ValueError("layer must be a positive integer")
    if isinstance(K, bool) or not isinstance(K, int) or K != 4:
        raise ValueError("the frozen Stage 2 result schema requires K=4")
    if len(alphas) < 2 or len(set(alphas)) != len(alphas):
        raise ValueError("alphas must contain at least two distinct values")
    if any(isinstance(alpha, bool) or not math.isfinite(alpha) or alpha < 0 for alpha in alphas):
        raise ValueError("alphas must be finite and nonnegative")
    if 0.0 not in alphas:
        raise ValueError("alphas must include 0.0 as the clean-generation point")
    if isinstance(h3_alpha, bool) or not math.isfinite(h3_alpha) or h3_alpha <= 0:
        raise ValueError("h3_alpha must be finite and positive")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must contain at least one unique seed")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("seeds must be nonnegative integers")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 10_000:
        raise ValueError("n_bootstrap must be an integer of at least 10000")


def _load_arm6_baseline(baseline_run: str | Path, model_revision: str, layer: int, d_model: int):
    baseline, config = load_run(baseline_run, device="cpu")
    if config.get("arm") != "tsae":
        raise ValueError("arm 6 requires a token-local T-SAE run")
    data_config = config.get("data", {})
    if data_config.get("layer") != layer + 1:
        raise ValueError("arm 6 checkpoint hidden-state hook does not match the Stage 2 layer")
    if data_config.get("drop_sink") is not True:
        raise ValueError("arm 6 checkpoint must use the Stage 3 attention-sink convention")
    if config.get("data", {}).get("pin", {}).get("model_revision") != model_revision:
        raise ValueError("arm 6 checkpoint model revision does not match Stage 2")
    metrics_path = Path(baseline_run) / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"arm 6 checkpoint metrics not found: {metrics_path}")
    metrics = json.loads(metrics_path.read_text())
    if metrics.get("arm") != "tsae" or metrics.get("model_revision") != model_revision:
        raise ValueError("arm 6 checkpoint metrics do not match its T-SAE config or Stage 2 model")
    scale = metrics.get("scale_c")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("arm 6 checkpoint metrics must contain a positive scale_c")
    if baseline.W_dec.ndim != 2 or baseline.W_dec.shape[1] != d_model:
        raise ValueError("arm 6 T-SAE decoder width does not match Stage 2 activations")
    return baseline.eval(), baseline.W_dec.detach().cpu(), float(scale)


def _span_windows(records: list[dict], activations: np.ndarray, K: int) -> torch.Tensor:
    if activations.ndim != 3 or len(records) != activations.shape[0]:
        raise ValueError("activations must be [record, token, d] and match record count")
    windows = []
    for index, record in enumerate(records):
        start = record["span"][0]
        if start + K > activations.shape[1]:
            raise ValueError(f"record {index} has fewer than K={K} activations after its span")
        windows.append(torch.from_numpy(np.array(activations[index, start : start + K])))
    return torch.stack(windows).float()


def _tokenize_prompt(tokenizer, text: str) -> list[int]:
    encoded = tokenizer(text, return_tensors="pt")
    input_ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    return input_ids[0].tolist()


def run_stage2(
    records_path: str | Path,
    activations_path: str | Path,
    model,
    tokenizer,
    *,
    layer: int,
    model_revision: str,
    K: int = 4,
    alphas: tuple[float, ...],
    h3_alpha: float,
    seeds: tuple[int, ...] = (0, 1, 2),
    baseline_run: str | Path | None = None,
    output_dir: str | Path = "results/stage2",
    n_bootstrap: int = 10_000,
) -> tuple[list[dict], list[dict]]:
    """Run one behavior; ``layer=8`` maps to hidden-state hook 9 and block index 8."""
    if not isinstance(model_revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", model_revision):
        raise ValueError("model_revision must be a pinned 40-character commit SHA")
    records = read_jsonl(records_path)
    _validate_run_settings(records, layer, K, alphas, h3_alpha, seeds, n_bootstrap)
    if any(record.get("synthetic", False) for record in records):
        raise ValueError("synthetic behavior records are test-only and cannot run Stage 2")
    records_path, activations_path = Path(records_path), Path(activations_path)
    manifest_path = activations_path.parent / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"activation manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("input_sha256") != compute_file_sha256(records_path):
        raise ValueError("activation manifest was built from a different behavior file")
    if manifest.get("behavior") != records[0]["behavior"]:
        raise ValueError("activation manifest behavior does not match the behavior records")
    if manifest.get("per_array_sha256", {}).get(activations_path.name) != compute_file_sha256(activations_path):
        raise ValueError("activation array checksum does not match its manifest")
    activations = np.load(activations_path, mmap_mode="r")
    if len(records) != activations.shape[0]:
        raise ValueError("behavior records and activation rows are not aligned")
    if manifest.get("N") != len(records):
        raise ValueError("activation manifest record count does not match behavior data")
    if manifest.get("model_revision") != model_revision:
        raise ValueError("activation and generation model revisions do not match")
    if not isinstance(manifest.get("model_name"), str) or not manifest["model_name"].strip():
        raise ValueError("activation manifest must record the model name")
    loaded_model_name = getattr(getattr(model, "config", None), "_name_or_path", None)
    if loaded_model_name and manifest.get("model_name") != loaded_model_name:
        raise ValueError("activation and generation model names do not match")
    expected_hook = layer + 1
    if expected_hook not in manifest.get("hooks", []):
        raise ValueError(f"activation manifest does not contain hidden_states hook {expected_hook}")
    kept, _ = filter_spans_in_G(records, "stage2")
    if len(kept) != len(records):
        kept_ids = {id(record) for record in kept}
        indices = [i for i, record in enumerate(records) if id(record) in kept_ids]
        activations = activations[indices]
        records = kept

    split = [record.get("split") for record in records]
    if any(value not in {"fit", "select", "test"} for value in split):
        raise ValueError("every Stage 2 record must have a fit, select, or test split")
    behavior = records[0]["behavior"]
    if any(record["behavior"] != behavior for record in records):
        raise ValueError("one Stage 2 run handles exactly one behavior")
    document_splits = {}
    for record, record_split in zip(records, split):
        previous_split = document_splits.setdefault(record["doc_id"], record_split)
        if previous_split != record_split:
            raise ValueError(f"document {record['doc_id']!r} appears in multiple data splits")
    windows = _span_windows(records, activations, K)
    labels = torch.tensor([record["label"] for record in records], dtype=torch.bool)
    fit = torch.tensor([value == "fit" for value in split])
    select = torch.tensor([value == "select" for value in split])
    test_indices = [i for i, value in enumerate(split) if value == "test"]
    if not fit.any() or not select.any() or not test_indices:
        raise ValueError("Stage 2 requires nonempty fit, select, and test splits")
    W = diff_in_means_window(windows[fit], labels[fit]).schedule
    v = diff_in_means_single(windows[fit], labels[fit]).schedule[0]

    baseline = dictionary = feature = None
    if baseline_run is not None:
        baseline, dictionary, baseline_scale = _load_arm6_baseline(
            baseline_run, model_revision, layer, activations.shape[-1],
        )
        baseline_codes = []
        with torch.inference_mode():
            for index in select.nonzero().flatten().tolist():
                # Stage 3 features use x_s=c*h_{s+1}; convert original token p
                # to SAE index s=p-1, dropping the attention sink first.
                x = torch.from_numpy(np.array(activations[index, 1:])).float()
                x = (x * baseline_scale).unsqueeze(0).to(next(baseline.parameters()).device)
                codes = baseline.encode(x, use_threshold=True)
                baseline_codes.append(codes[0, :, records[index]["span"][0] - 1].cpu())
        selected_records = [record for i, record in enumerate(records) if select[i]]
        feature = select_feature(
            torch.stack(baseline_codes),
            torch.tensor([record["label"] for record in selected_records]),
            split="validation",
        )

    # The same prompts and stable row IDs are reused across arms, strengths, and seeds.
    test_records = [records[i] for i in test_indices]
    if any(record.get("synthetic", False) for record in test_records):
        raise ValueError("synthetic behavior records are test-only and cannot be scored")
    if any(
        _tokenize_prompt(tokenizer, record["text"]) != record["token_ids"]
        for record in test_records
    ):
        raise ValueError("tokenizer output does not match behavior record token_ids")
    check_judge_staged()
    judge_dir = Path(output_dir) / "judge-cache"
    completion_paths = set()
    arm_ids = [(name, number) for name, number in ARMS.items() if number != 6 or baseline_run is not None]
    for seed in seeds:
        for name, arm in arm_ids:
            strengths = (None,) if arm == 8 else alphas
            for alpha in strengths:
                for start in sorted({record["span"][0] for record in test_records}):
                    members = [
                        (index, record) for index, record in enumerate(test_records)
                        if record["span"][0] == start
                    ]
                    schedule = build_schedule(
                        name, alpha=alpha, K=K, v=v, W=W,
                        dictionary=dictionary, feature_index=feature,
                    )
                    # The CLI layer is the Stage 1 label (L8 -> hidden_states[9]);
                    # InjectionSpec uses the one-based transformer block index.
                    spec = None if schedule is None else InjectionSpec(layer + 1, start, schedule, float(alpha))
                    generated = generate_completions(
                        model, tokenizer, [record["text"] for _, record in members], spec,
                        behavior=behavior, arm=arm, seed=seed,
                        output_dir=Path(output_dir) / "completions",
                        alpha=alpha,
                        prompt_indices=[index for index, _ in members],
                        model_name=manifest["model_name"], model_revision=model_revision,
                    )
                    completion_alpha = 0.0 if alpha is None else float(alpha)
                    completion_paths.add(
                        Path(output_dir) / "completions" / behavior / str(arm)
                        / f"{completion_alpha}.jsonl"
                    )
                    for row in generated:
                        source = test_records[row["prompt_index"]]
                        expected_tokens = source["token_ids"]
                        if row["prompt_token_ids"] != expected_tokens:
                            raise ValueError("tokenizer output does not match behavior record token_ids")

    regeneration_rows = regeneration_profile(
        behavior, layer + 1, K, h3_alpha, model, test_records, W,
        seeds=seeds, n_bootstrap=n_bootstrap,
    )

    # vLLM reserves most GPU memory for the judge. Move the generator off the
    # device after generation and H3 so both large models never share the GPU.
    if hasattr(model, "to"):
        model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    scored = []
    for path in sorted(completion_paths):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                generated = json.loads(line)
                if generated["seed"] not in seeds or generated["prompt_index"] >= len(test_records):
                    continue
                source = test_records[generated["prompt_index"]]
                if generated["prompt_token_ids"] != source["token_ids"]:
                    raise ValueError("tokenizer output does not match behavior record token_ids")
                result = score({
                    **source, **generated, "K": K, "judge_id": JUDGE_ID,
                    "n_candidates": "",
                }, cache_dir=judge_dir)
                if "judge_error" in result:
                    raise RuntimeError(
                        "judge failed after retries for "
                        f"behavior={behavior}, arm={generated['arm']}, alpha={generated['alpha']}, "
                        f"seed={generated['seed']}, prompt_index={generated['prompt_index']}: "
                        f"{result['judge_error']}"
                    )
                scored.append({
                    "behavior": behavior,
                    "text": source["text"],
                    "token_ids": source["token_ids"],
                    "span": source["span"],
                    "label": source["label"],
                    "arm": generated["arm"],
                    "K": K,
                    "alpha": generated["alpha"],
                    "seed": generated["seed"],
                    "doc_id": source["doc_id"],
                    "prompt_index": generated["prompt_index"],
                    "success": result["success"],
                    "fluency": result["fluency"],
                    "judge_id": result["judge_id"],
                    "n_candidates": "",
                })

    git_sha = _git_sha()
    arms_rows = sweep_alpha(scored, n_bootstrap=n_bootstrap, git_sha=git_sha)
    arms_path = Path(output_dir) / "arms.csv"
    _write_rows(arms_path, arms_rows, ("behavior", "arm", "K", "alpha", "seed"))
    write_regeneration_results(regeneration_rows, git_sha, Path(output_dir) / "regeneration.csv")
    return arms_rows, regeneration_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Stage 2 steering experiment")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--activations", type=Path, required=True, help="Stage 1 hs<hook>.npy file")
    parser.add_argument("--baseline-run", type=Path, help="optional token-local T-SAE run for arm 6")
    parser.add_argument("--model", default="EleutherAI/pythia-160m")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--alphas", type=float, nargs="+", required=True)
    parser.add_argument("--h3-alpha", type=float, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", type=Path, default=Path("results/stage2"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    check_judge_staged()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.float32,
    ).to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    run_stage2(
        args.records, args.activations, model, tokenizer,
        layer=args.layer, alphas=tuple(args.alphas), h3_alpha=args.h3_alpha,
        model_revision=args.revision,
        seeds=tuple(args.seeds), baseline_run=args.baseline_run,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
