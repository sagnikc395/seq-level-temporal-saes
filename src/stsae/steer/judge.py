"""AxBench-style judge provisioning and scoring (PLAN.md 3.2)."""

from __future__ import annotations

import argparse

JUDGE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
JUDGE_REVISION = "3ca5f5bff0f44b2b436a9aba99b900ab157c9a27"


def stage_judge(cache_dir: str | None = None) -> str:
    """Download the pinned judge on a network-enabled node into the shared HF cache."""
    if cache_dir is None:
        import os

        cache_dir = os.environ.get("HF_HOME")
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=JUDGE_MODEL,
        revision=JUDGE_REVISION,
        cache_dir=cache_dir,
        local_files_only=False,
    )


def check_judge_staged(cache_dir: str | None = None) -> str:
    """Resolve the pinned snapshot offline, failing before a scoring job is submitted."""
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            repo_id=JUDGE_MODEL,
            revision=JUDGE_REVISION,
            cache_dir=cache_dir,
            local_files_only=True,
        )
    except OSError as exc:
        raise RuntimeError("Pinned judge weights are not staged; run stage_judge.sbatch first") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage the pinned Stage 2 judge weights")
    parser.add_argument("--cache-dir", help="Hugging Face cache directory (defaults to HF_HOME)")
    parser.add_argument("--check", action="store_true", help="require the snapshot to be cached offline")
    args = parser.parse_args()
    print((check_judge_staged if args.check else stage_judge)(args.cache_dir))


def score(*args, **kwargs):
    raise NotImplementedError("#20")


def replay(*args, **kwargs):
    raise NotImplementedError("#20")


if __name__ == "__main__":
    main()


