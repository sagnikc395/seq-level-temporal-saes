"""Activation cache: write once on Unity scratch, read from ~40 training runs.

The one structural difference from a standard SAE pipeline: **shuffling happens
at the window level, never the token level**, because convolution needs
contiguous sequences.  Within-window order is preserved by necessity; say so in
the paper (PLAN.md 4.1).

Layout on disk::

    <root>/meta.json                 # window_len, d_model, n_windows, scale, ...
    <root>/shard_00000.safetensors   # {"acts": bf16 [n_windows, L, d]}
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from safetensors.torch import load_file, save_file


@dataclass
class CacheMeta:
    model_name: str
    layer: int
    window_len: int
    d_model: int
    n_windows: int
    n_shards: int
    dtype: str = "bfloat16"
    scale: float = 1.0  # multiply activations by this so E||x||_2 = sqrt(d)

    def save(self, root: Path) -> None:
        (root / "meta.json").write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, root: Path) -> "CacheMeta":
        return cls(**json.loads((Path(root) / "meta.json").read_text()))


def shard_path(root: Path, i: int) -> Path:
    return Path(root) / f"shard_{i:05d}.safetensors"


# --------------------------------------------------------------------- write


@torch.no_grad()
def cache_activations(
    model_name: str,
    layer: int,
    root: str | Path,
    n_tokens: int,
    window_len: int = 256,
    windows_per_shard: int = 4096,
    batch_size: int = 16,
    device: str = "cuda",
    shard_range: tuple[int, int] | None = None,
    seed: int = 0,
) -> CacheMeta:
    """Run the LM over Pile windows and write residual-stream shards.

    ``shard_range`` lets a SLURM array split the work; each task writes a
    disjoint set of shard files and only task 0 writes ``meta.json``.
    """
    from transformers import AutoModelForCausalLM

    from .windows import stream_windows

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    n_windows = n_tokens // window_len
    n_shards = math.ceil(n_windows / windows_per_shard)
    lo, hi = shard_range if shard_range is not None else (0, n_shards)

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()
    d_model = model.config.hidden_size

    stream = stream_windows(model_name, window_len=window_len, max_windows=n_windows, seed=seed)

    sq_sum, n_vec = 0.0, 0
    buf: list[torch.Tensor] = []
    shard_i = 0
    written = 0
    batch: list[torch.Tensor] = []

    def flush_batch() -> None:
        nonlocal sq_sum, n_vec
        if not batch:
            return
        ids = torch.stack(batch).to(device)
        out = model(ids, output_hidden_states=True)
        acts = out.hidden_states[layer].to(torch.bfloat16).cpu()  # [B, L, d]
        sq_sum += float(acts.float().norm(dim=-1).sum())
        n_vec += acts.shape[0] * acts.shape[1]
        buf.extend(acts.unbind(0))
        batch.clear()

    for window in stream:
        batch.append(torch.from_numpy(window).long())
        if len(batch) == batch_size:
            flush_batch()
        while len(buf) >= windows_per_shard:
            if lo <= shard_i < hi:
                save_file({"acts": torch.stack(buf[:windows_per_shard])}, str(shard_path(root, shard_i)))
                written += 1
            buf = buf[windows_per_shard:]
            shard_i += 1
            if shard_i >= hi:
                break
        if shard_i >= hi:
            break
    flush_batch()
    if buf and lo <= shard_i < hi:
        save_file({"acts": torch.stack(buf)}, str(shard_path(root, shard_i)))
        written += 1

    mean_norm = sq_sum / max(n_vec, 1)
    meta = CacheMeta(
        model_name=model_name,
        layer=layer,
        window_len=window_len,
        d_model=d_model,
        n_windows=n_windows,
        n_shards=n_shards,
        scale=math.sqrt(d_model) / mean_norm if mean_norm > 0 else 1.0,
    )
    if lo == 0:
        meta.save(root)
    print(f"wrote {written} shards to {root} (shards {lo}..{min(hi, n_shards) - 1})")
    return meta


# ---------------------------------------------------------------------- read


class CachedShardLoader:
    """Infinite batch iterator over cached windows, shuffled at window level."""

    def __init__(
        self,
        root: str | Path,
        batch_size: int = 16,
        shuffle_buffer: int = 4096,
        seed: int = 0,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        shard_filter=None,
    ):
        self.root = Path(root)
        self.meta = CacheMeta.load(self.root)
        self.batch_size = batch_size
        self.shuffle_buffer = shuffle_buffer
        self.device = device
        self.dtype = dtype
        self.rng = random.Random(seed)
        self.shards = sorted(self.root.glob("shard_*.safetensors"))
        if shard_filter is not None:
            self.shards = [s for s in self.shards if shard_filter(s)]
        if not self.shards:
            raise FileNotFoundError(f"no shards under {self.root}")

    @property
    def d_model(self) -> int:
        return self.meta.d_model

    def _windows(self) -> Iterator[torch.Tensor]:
        order = list(self.shards)
        while True:
            self.rng.shuffle(order)
            for path in order:
                acts = load_file(str(path))["acts"]  # [n, L, d]
                idx = torch.randperm(acts.shape[0], generator=torch.Generator().manual_seed(self.rng.randrange(1 << 30)))
                for i in idx.tolist():
                    yield acts[i]

    def __iter__(self) -> Iterator[torch.Tensor]:
        buf: list[torch.Tensor] = []
        src = self._windows()
        for window in src:
            buf.append(window)
            if len(buf) < self.shuffle_buffer:
                continue
            chunk = []
            for _ in range(self.batch_size):
                j = self.rng.randrange(len(buf))
                buf[j], buf[-1] = buf[-1], buf[j]
                chunk.append(buf.pop())
            yield self._collate(chunk)

    def _collate(self, chunk: list[torch.Tensor]) -> torch.Tensor:
        x = torch.stack(chunk).to(self.device, dtype=self.dtype, non_blocking=True)
        return x * self.meta.scale


class OnTheFlyLoader:
    """Fallback for M2/Gemma, where 920 GB of scratch I/O may cost more than
    recomputing.  Same interface as :class:`CachedShardLoader`."""

    def __init__(
        self,
        model_name: str,
        layer: int,
        batch_size: int = 16,
        window_len: int = 256,
        seed: int = 0,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        scale: float = 1.0,
    ):
        from transformers import AutoModelForCausalLM

        from .windows import stream_windows

        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()
        self.layer = layer
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype
        self.scale = scale
        self.d_model = self.model.config.hidden_size
        self._stream = lambda: stream_windows(model_name, window_len=window_len, seed=seed)

    @torch.no_grad()
    def __iter__(self) -> Iterator[torch.Tensor]:
        while True:
            batch: list[torch.Tensor] = []
            for window in self._stream():
                batch.append(torch.from_numpy(window).long())
                if len(batch) < self.batch_size:
                    continue
                ids = torch.stack(batch).to(self.device)
                hs = self.model(ids, output_hidden_states=True).hidden_states[self.layer]
                batch = []
                yield hs.to(self.dtype) * self.scale


FIXTURE_KEYS = ("acts", "token_ids", "doc_id")


def load_fixture(path: str | Path) -> dict:
    """Read ``tests/fixtures/tiny_acts.npz``: ``acts [W,L,d]`` float32, and the
    ``token_ids [W,L]`` / ``doc_id [W,L]`` that produced them (#1).

    A fixture without the token keys is a broken Stage 1 / Stage 2 contract, so
    this raises instead of letting a caller skip past it.
    """
    z = np.load(path)
    missing = [k for k in FIXTURE_KEYS if k not in z.files]
    if missing:
        raise KeyError(
            f"{path}: fixture is missing {missing} (version "
            f"{int(z['version']) if 'version' in z.files else 1}, need >= 2); "
            "regenerate it with `python scripts/make_fixture.py --synthetic`"
        )
    return {
        "acts": torch.from_numpy(z["acts"].astype(np.float32)),
        "token_ids": torch.from_numpy(z["token_ids"].astype(np.int64)),
        "doc_id": torch.from_numpy(z["doc_id"].astype(np.int64)),
        "version": int(z["version"]),
        "model": str(z["model"]),
        "layer": int(z["layer"]),
        "eos_id": int(z["eos_id"]),
        "seed": int(z["seed"]),
    }


class TensorLoader:
    """Laptop/CI loader over an in-memory tensor (``tests/fixtures/tiny_acts``)."""

    def __init__(self, acts: torch.Tensor, batch_size: int = 8, seed: int = 0, device: str = "cpu",
                 dtype: torch.dtype = torch.float32, scale: float | None = None):
        self.acts = acts
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype
        self.d_model = acts.shape[-1]
        self.g = torch.Generator().manual_seed(seed)
        if scale is None:
            mean_norm = float(acts.float().norm(dim=-1).mean())
            scale = math.sqrt(self.d_model) / mean_norm if mean_norm > 0 else 1.0
        self.scale = scale

    def __iter__(self) -> Iterator[torch.Tensor]:
        n = self.acts.shape[0]
        while True:
            idx = torch.randperm(n, generator=self.g)
            for i in range(0, n - self.batch_size + 1, self.batch_size):
                yield self.acts[idx[i : i + self.batch_size]].to(self.device, dtype=self.dtype) * self.scale


def build_loader(cfg: dict, device: str, seed: int = 0):
    """Dispatch on ``cfg['data']['kind']``: cached | onthefly | tensor."""
    dcfg = dict(cfg["data"])
    kind = dcfg.pop("kind", "cached")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    if kind == "cached":
        return CachedShardLoader(seed=seed, device=device, dtype=dtype, **dcfg)
    if kind == "onthefly":
        return OnTheFlyLoader(seed=seed, device=device, dtype=dtype, **dcfg)
    if kind == "tensor":
        acts = torch.load(dcfg.pop("path"), map_location="cpu")
        return TensorLoader(acts, seed=seed, device=device, dtype=dtype, **dcfg)
    raise ValueError(f"unknown data kind {kind!r}")
