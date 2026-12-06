"""Verify the full COOK cache and apply the Stage 3 smoke gate to a fresh run."""
import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import safe_open

from cache_acts_jsonl import MODEL, REVISION
from stsae.data.activations import (
    MANIFEST, CacheMeta, assert_provenance_matches, shard_path, verify_cache,
)
from stsae.data.windows import DEFAULT_DATASET
from stsae.train.config import load_config
from stsae.train.loop import train

WINDOW_LEN = 256
CACHE_WINDOWS = 150_000_000 // WINDOW_LEN


def verify_stage3_cache(root: Path, pile_revision: str) -> dict:
    meta = CacheMeta.load(root)
    pinned = dict(model_name=MODEL, model_revision=REVISION, dataset=DEFAULT_DATASET,
                  dataset_revision=pile_revision)
    assert_provenance_matches(meta, pinned, where=str(root))
    if (meta.layer, meta.window_len, meta.d_model, meta.n_windows, meta.n_tokens,
            meta.split, meta.dataset_config, meta.dtype) != (
                8, WINDOW_LEN, 768, CACHE_WINDOWS, CACHE_WINDOWS * WINDOW_LEN,
                "train", "default", "bfloat16",
            ) or not math.isfinite(meta.scale) or meta.scale <= 0 or meta.n_shards <= 0:
        raise ValueError(f"{root}: expected a complete Pythia-160M layer-8 Stage 3 cache")

    expected = {shard_path(root, i).name for i in range(meta.n_shards)}
    shards = sorted(root.glob("shard_*.safetensors"))
    if {path.name for path in shards} != expected:
        raise ValueError(f"{root}: shard names do not match meta.json")
    n_windows = 0
    for path in shards:
        with safe_open(path, framework="pt") as shard:
            acts = shard.get_slice("acts")
            shape = acts.get_shape()
            if len(shape) != 3 or shape[0] == 0 or shape[1:] != [WINDOW_LEN, 768] or acts.get_dtype() != "BF16":
                raise ValueError(f"{path}: unexpected activation shape {shape} or dtype {acts.get_dtype()}")
            n_windows += shape[0]
    if n_windows != meta.n_windows:
        raise ValueError(f"{root}: found {n_windows} windows, expected {meta.n_windows}")

    manifest_path = root / MANIFEST
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (any(manifest.get(key) != value for key, value in asdict(meta).items())
                or manifest["shards"].keys() != expected):
            raise ValueError(f"{manifest_path}: manifest and cache metadata disagree")
    fixture = Path("tests/fixtures/tiny_acts.npz")
    verify_cache(root, fixture=fixture if fixture.exists() else None,
                 resolve=False, build_if_missing=True)
    return pinned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("pile_revision")
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.exit(1, "Stage 3 smoke requires CUDA\n")
    pins = verify_stage3_cache(args.cache, args.pile_revision)
    args.results.mkdir(parents=True, exist_ok=False)
    cfg = load_config("configs/base.yaml", overrides=[
        "device=cuda", "train.total_tokens=1000000", "model.n_atoms=256",
        "model.k=5", "model.kernel_width=4", "wandb.enabled=false", "tag=smoke",
    ])
    cfg["data"].update(root=str(args.cache), pin=pins)
    run = train(cfg, results_root=args.results, resume=False)
    metrics = json.loads((run / "metrics.json").read_text())
    fve = metrics["fve"]
    passed = math.isfinite(fve) and fve > 0.50
    print(f"FVE = {fve:.6f}   gate > 0.50   {'PASS' if passed else 'FAIL'}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
