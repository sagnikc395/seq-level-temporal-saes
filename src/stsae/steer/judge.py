"""Pinned local AxBench-style judge and response cache (PLAN.md 3.2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

from stsae.steer.prompts import PROMPT_SHA256, PROMPT_TEMPLATE

try:
    from huggingface_hub import snapshot_download
except ImportError:
    snapshot_download = None

try:
    from vllm import LLM, SamplingParams
except ImportError:
    LLM = SamplingParams = None

JUDGE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
JUDGE_REVISION = "3ca5f5bff0f44b2b436a9aba99b900ab157c9a27"
JUDGE_ID = f"{JUDGE_MODEL}@{JUDGE_REVISION}"


def stage_judge(cache_dir: str | None = None) -> str:
    """Download the pinned judge on a network-enabled node into the shared HF cache."""
    if snapshot_download is None:
        raise RuntimeError("Install the judge dependencies with `uv sync --extra judge`")
    if cache_dir is None:
        cache_dir = os.environ.get("HF_HOME")

    return snapshot_download(
        repo_id=JUDGE_MODEL,
        revision=JUDGE_REVISION,
        cache_dir=cache_dir,
        local_files_only=False,
    )


def check_judge_staged(cache_dir: str | None = None) -> str:
    """Resolve the pinned snapshot offline, failing before a scoring job is submitted."""
    if snapshot_download is None:
        raise RuntimeError("Install the judge dependencies with `uv sync --extra judge`")

    try:
        return snapshot_download(
            repo_id=JUDGE_MODEL,
            revision=JUDGE_REVISION,
            cache_dir=cache_dir,
            local_files_only=True,
        )
    except OSError as exc:
        raise RuntimeError("Pinned judge weights are not staged; run stage_judge.sbatch first") from exc


def _parse_scores(response: str) -> dict[str, float]:
    start = response.find("{")
    if start < 0:
        raise ValueError("judge response did not contain a JSON object")
    result, _end = json.JSONDecoder().raw_decode(response[start:])
    if not isinstance(result, dict):
        raise ValueError("judge response must be a JSON object")
    scores = {}
    for name in ("success", "fluency"):
        value = result.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"judge response field {name!r} must be numeric")
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"judge response field {name!r} must be between 0 and 1")
        scores[name] = value
    return scores


@lru_cache(maxsize=1)
def _load_local_judge():
    if LLM is None or SamplingParams is None:
        raise RuntimeError("Install the judge dependencies with `uv sync --extra judge`")
    gpu_memory_utilization = float(os.environ.get("STSAE_JUDGE_GPU_MEMORY_UTILIZATION", "0.9"))
    max_num_seqs = int(os.environ.get("STSAE_JUDGE_MAX_NUM_SEQS", "32"))
    return LLM(
        model=check_judge_staged(),
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
    )


def _generate_responses(prompts: Sequence[str]) -> list[str]:
    if not prompts:
        return []
    output = _load_local_judge().generate(
        list(prompts), SamplingParams(temperature=0, max_tokens=128, seed=0),
        use_tqdm=False,
    )
    if len(output) != len(prompts):
        raise RuntimeError(
            f"judge returned {len(output)} outputs for {len(prompts)} prompts"
        )
    return [row.outputs[0].text for row in output]


def _generate_response(prompt: str) -> str:
    return _generate_responses([prompt])[0]


def _write_cache(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(result, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def _prepare_request(
    completion: str | dict,
    behavior: str,
    prompt: str,
    cache_dir: str | Path,
) -> dict:
    if isinstance(completion, dict):
        record = dict(completion)
        completion = record.get("completion", "")
        behavior = record.get("behavior", behavior)
        prompt = record.get("prompt", prompt)
    else:
        record = {"completion": completion, "behavior": behavior, "prompt": prompt}
    if not isinstance(completion, str) or not completion.strip():
        raise ValueError("completion must be a nonempty string")

    judge_prompt = PROMPT_TEMPLATE.format(
        behavior=json.dumps(behavior, ensure_ascii=False),
        prompt=json.dumps(prompt, ensure_ascii=False),
        completion=json.dumps(completion, ensure_ascii=False),
    )
    completion_hash = hashlib.sha256(completion.encode()).hexdigest()
    cache_key = hashlib.sha256(
        json.dumps(
            {
                "judge_id": JUDGE_ID,
                "prompt_sha256": PROMPT_SHA256,
                "request": judge_prompt,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    cache_path = Path(cache_dir) / f"{cache_key}.json"
    metadata = {
        **record,
        "judge_id": JUDGE_ID,
        "judge_model": JUDGE_MODEL,
        "judge_revision": JUDGE_REVISION,
        "prompt_sha256": PROMPT_SHA256,
        "completion_sha256": completion_hash,
        "judge_cache_key": cache_key,
    }
    return {
        "metadata": metadata,
        "judge_prompt": judge_prompt,
        "cache_key": cache_key,
        "cache_path": cache_path,
    }


def _cached_score_is_valid(cached: dict) -> bool:
    try:
        scores = (cached["success"], cached["fluency"])
        return all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and 0 <= value <= 1
            for value in scores
        )
    except (KeyError, TypeError):
        return False


_CACHE_FIELDS = (
    "judge_id", "judge_model", "judge_revision", "prompt_sha256",
    "completion_sha256", "judge_cache_key", "success", "fluency",
    "judge_attempts", "judge_response", "judge_error",
)


def _read_cache(path: Path, cache_key: str, connection) -> dict | None:
    if connection is not None:
        cached = connection.execute(
            "SELECT payload FROM judge_scores WHERE cache_key = ?", (cache_key,),
        ).fetchone()
        if cached is not None:
            try:
                value = json.loads(cached[0])
            except json.JSONDecodeError:
                value = None
            if isinstance(value, dict):
                return value
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


def _persist_cache(path: Path, cache_key: str, result: dict, connection) -> None:
    if connection is None:
        _write_cache(path, result)
        return
    compact = {key: result[key] for key in _CACHE_FIELDS if key in result}
    connection.execute(
        "INSERT OR REPLACE INTO judge_scores(cache_key, payload) VALUES (?, ?)",
        (cache_key, json.dumps(compact, ensure_ascii=False)),
    )


def score_many(
    completions: Sequence[str | dict],
    *,
    behavior: str = "",
    prompt: str = "",
    cache_dir: str | Path = "results/stage2/judge-cache",
    replay: bool = False,
    generate_responses: Callable[[Sequence[str]], Sequence[str]] | None = None,
    max_retries: int = 2,
    batch_size: int = 32,
    cache_db: str | Path | None = None,
) -> list[dict]:
    """Score completions in ordered batches with per-request cache and retries.

    Duplicate judge requests are generated once and expanded back to their
    input rows. Only requests with a malformed response or inference failure
    are retried; successful peers in that batch remain cached.
    """
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(replay, bool):
        raise ValueError("replay must be a boolean")
    if generate_responses is not None and not callable(generate_responses):
        raise ValueError("generate_responses must be callable when provided")

    connection = None
    if cache_db is not None:
        database = Path(cache_db)
        database.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(database, timeout=60)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS judge_scores "
            "(cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
    try:
        return _score_many_prepared(
            completions, behavior, prompt, cache_dir, replay,
            generate_responses, max_retries, batch_size, connection,
        )
    finally:
        if connection is not None:
            connection.commit()
            connection.close()


def _score_many_prepared(
    completions,
    behavior,
    prompt,
    cache_dir,
    replay,
    generate_responses,
    max_retries,
    batch_size,
    connection,
) -> list[dict]:
    prepared = [
        _prepare_request(item, behavior, prompt, cache_dir)
        for item in completions
    ]
    if not prepared:
        return []

    output_by_key = {}
    pending = {}
    for item in prepared:
        key = item["cache_key"]
        if key in output_by_key or key in pending:
            continue
        cached = _read_cache(item["cache_path"], key, connection)
        if isinstance(cached, dict) and (
            ("judge_error" in cached and replay)
            or ("judge_error" not in cached and _cached_score_is_valid(cached))
        ):
            output_by_key[key] = cached
            continue
        if replay:
            if item["cache_path"].exists() or cached is not None:
                raise ValueError(f"judge cache entry is invalid: {item['cache_path']}")
            raise FileNotFoundError(f"no cached judge response for {key}")
        pending[key] = item

    generator = generate_responses or _generate_responses
    active_keys = list(pending)
    last_errors = {}
    last_responses = {}
    for attempt in range(1, max_retries + 2):
        failed_keys = []
        for offset in range(0, len(active_keys), batch_size):
            batch_keys = active_keys[offset : offset + batch_size]
            batch_prompts = [pending[key]["judge_prompt"] for key in batch_keys]
            try:
                responses = list(generator(batch_prompts))
                if len(responses) != len(batch_keys):
                    raise RuntimeError(
                        f"judge returned {len(responses)} outputs for {len(batch_keys)} prompts"
                    )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                for key in batch_keys:
                    last_errors[key] = error
                    last_responses[key] = None
                    failed_keys.append(key)
                continue

            for key, response in zip(batch_keys, responses):
                last_responses[key] = response if isinstance(response, str) else None
                try:
                    if not isinstance(response, str):
                        raise ValueError("judge response must be text")
                    scores = _parse_scores(response)
                except Exception as exc:
                    last_errors[key] = f"{type(exc).__name__}: {exc}"
                    failed_keys.append(key)
                    continue
                result = {
                    **pending[key]["metadata"],
                    **scores,
                    "judge_attempts": attempt,
                    "judge_response": response,
                }
                _persist_cache(
                    pending[key]["cache_path"], key, result, connection,
                )
                output_by_key[key] = result
        active_keys = failed_keys
        if not active_keys:
            break

    for key in active_keys:
        result = {
            **pending[key]["metadata"],
            "judge_attempts": max_retries + 1,
            "judge_response": last_responses.get(key),
            "judge_error": last_errors.get(key, "RuntimeError: no valid judge response"),
        }
        _persist_cache(pending[key]["cache_path"], key, result, connection)
        output_by_key[key] = result

    results = []
    for item in prepared:
        cached_or_generated = output_by_key[item["cache_key"]]
        judge_result = {
            key: cached_or_generated[key]
            for key in (
                "success", "fluency", "judge_attempts", "judge_response", "judge_error",
            )
            if key in cached_or_generated
        }
        results.append({**cached_or_generated, **item["metadata"], **judge_result})
    return results


def score(
    completion: str | dict,
    behavior: str = "",
    prompt: str = "",
    cache_dir: str | Path = "results/stage2/judge-cache",
    replay: bool = False,
    generate_response: Callable[[str], str] | None = None,
    max_retries: int = 2,
) -> dict:
    """Score one completion, caching successful scores and errors by request hash."""
    batch_generator = None
    if generate_response is not None:
        if not callable(generate_response):
            raise ValueError("generate_response must be callable when provided")
        batch_generator = lambda prompts: [generate_response(item) for item in prompts]
    return score_many(
        [completion], behavior=behavior, prompt=prompt, cache_dir=cache_dir,
        replay=replay, generate_responses=batch_generator, max_retries=max_retries,
        batch_size=1,
    )[0]


def replay(completion: str | dict, **kwargs) -> dict:
    """Return a previously cached score without loading or calling the judge."""
    return score(completion, replay=True, **kwargs)


def score_file(
    input_path: str | Path,
    output_path: str | Path,
    cache_dir: str | Path = "results/stage2/judge-cache",
    replay_only: bool = False,
    max_retries: int = 2,
    batch_size: int = 32,
    cache_db: str | Path | None = None,
) -> list[dict]:
    """Score a JSONL completion file in batches into a separate JSONL file."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    input_path, output_path = Path(input_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    results = []
    with input_path.open(encoding="utf-8") as source, temporary_path.open(
        "w", encoding="utf-8",
    ) as destination:
        batch = []
        for line in source:
            if not line.strip():
                continue
            batch.append(json.loads(line))
            if len(batch) == batch_size:
                scored = score_many(
                    batch, cache_dir=cache_dir, replay=replay_only,
                    max_retries=max_retries, batch_size=batch_size,
                    cache_db=cache_db,
                )
                for row in scored:
                    destination.write(json.dumps(row, ensure_ascii=False) + "\n")
                results.extend(scored)
                batch.clear()
        if batch:
            scored = score_many(
                batch, cache_dir=cache_dir, replay=replay_only,
                max_retries=max_retries, batch_size=batch_size,
                cache_db=cache_db,
            )
            for row in scored:
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")
            results.extend(scored)
    temporary_path.replace(output_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage or run the pinned Stage 2 judge")
    parser.add_argument("--cache-dir", help="Hugging Face cache directory (defaults to HF_HOME)")
    parser.add_argument("--check", action="store_true", help="require the snapshot to be cached offline")
    parser.add_argument("--score", type=Path, help="score completions from this JSONL file")
    parser.add_argument("--out", type=Path, help="scored JSONL output path")
    parser.add_argument("--judge-cache", type=Path, default=Path("results/stage2/judge-cache"))
    parser.add_argument("--replay", action="store_true", help="read scores from cache only")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--judge-cache-db", type=Path)
    args = parser.parse_args()
    if args.score:
        output = args.out or args.score.with_name(args.score.stem + ".scored.jsonl")
        score_file(
            args.score,
            output,
            cache_dir=args.judge_cache,
            replay_only=args.replay,
            max_retries=args.max_retries,
            batch_size=args.batch_size,
            cache_db=args.judge_cache_db,
        )
        print(output)
    elif args.replay:
        parser.error("--replay requires --score")
    else:
        print((check_judge_staged if args.check else stage_judge)(args.cache_dir))


if __name__ == "__main__":
    main()
