"""``python -m stsae.cache_acts`` -- build the shared activation cache.

Cache once, read from ~40 training runs.  Splitting across a SLURM array is a
matter of handing each task a disjoint shard range.  With the same seed and
shard size, a 50M-token cache is shard-for-shard the prefix of the 150M one.
"""

from __future__ import annotations

import argparse
import math

from .data.activations import cache_activations


def main() -> None:
    ap = argparse.ArgumentParser(prog="stsae.cache_acts")
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=150_000_000)
    ap.add_argument("--window-len", type=int, default=256)
    ap.add_argument("--windows-per-shard", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-revision", default="main", help="resolved to a commit sha and pinned in meta.json (#45)")
    ap.add_argument("--dataset-revision", default="main")
    ap.add_argument("--dataset-config", default="", help="dataset config name; recorded in meta.json (#45)")
    ap.add_argument("--text", help="staged Pile train JSONL, with both revisions set to commit SHAs")
    args = ap.parse_args()
    if args.text and (args.n_tasks != 1 or args.task_id != 0):
        ap.error("--text requires a single cache task")

    n_windows = args.tokens // args.window_len
    n_shards = math.ceil(n_windows / args.windows_per_shard)
    per_task = math.ceil(n_shards / args.n_tasks)
    lo = args.task_id * per_task
    hi = min(lo + per_task, n_shards)
    if lo >= hi:
        print(f"task {args.task_id}: nothing to do ({n_shards} shards, {args.n_tasks} tasks)")
        return

    cache_activations(
        model_name=args.model,
        layer=args.layer,
        root=args.out,
        n_tokens=args.tokens,
        window_len=args.window_len,
        windows_per_shard=args.windows_per_shard,
        batch_size=args.batch_size,
        device=args.device,
        shard_range=(lo, hi),
        # Each task re-streams the corpus from the same seed, so shard i holds
        # the same windows no matter which task writes it.
        seed=args.seed,
        model_revision=args.model_revision,
        dataset_revision=args.dataset_revision,
        dataset_config=args.dataset_config,
        text_path=args.text,
    )


if __name__ == "__main__":
    main()
