"""Activation cache: write once on Unity scratch, read from ~40 training runs.

The one structural difference from a standard SAE pipeline: **shuffling happens
at the window level, never the token level**, because convolution needs
contiguous sequences.  Within-window order is preserved by necessity; say so in
the paper (PLAN.md 4.1).

Layout on disk::

    <root>/meta.json                 # window_len, d_model, n_windows, scale, provenance
    <root>/shard_00000.safetensors   # {"acts": bf16 [n_windows, L, d]}
    <root>/manifest.json             # meta + {shard: {bytes, sha256}}, written by --manifest

``python -m stsae.data.activations --manifest ROOT`` hashes a finished cache;
``--verify ROOT`` is the #3 gate (shards vs manifest, mean norm vs the fixture).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ..config import PINNABLE_FIELDS as PINNABLE_FIELDS
from ._hashing import compute_file_sha256

@dataclass
class CacheMeta:
    model_name: str
    layer: int
    window_len: int
    d_model: int
    n_windows: int
    n_shards: int
    dtype: str = "bfloat16"
    # The fixed scale c (#25): one number per cache, measured over p >= 1 (the
    # sink is dropped before x is formed) so E||x||_2 = sqrt(d).  Loaders read
    # it; none of them re-estimates it.
    scale: float = 1.0
    # Provenance (#3, #45): resolved commit shas, never a moving branch name --
    # "The Pile" and HF model revisions move, and FVE is not comparable across that.
    n_tokens: int = 0
    model_revision: str = ""
    dataset: str = ""
    dataset_config: str = ""
    dataset_revision: str = ""
    split: str = ""
    command: list[str] = field(default_factory=list)

    def provenance(self) -> dict:
        """The :data:`PROVENANCE_FIELDS` subset: what identifies the data and
        the weights this cache was built from, and nothing else.  One accessor,
        so the manifest, ``metrics.json`` and the loader assertion cannot drift
        apart (#45)."""
        return {k: getattr(self, k) for k in PROVENANCE_FIELDS}

    def save(self, root: Path) -> None:
        (root / "meta.json").write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, root: Path) -> "CacheMeta":
        return cls(**json.loads((Path(root) / "meta.json").read_text()))


# ------------------------------------------------------------ provenance (#45)

# What identifies the inputs of a cache: the dataset repo, its config name, its
# revision and split, plus the model repo and its revision.  Both revisions are
# resolved commit shas at cache time -- "The Pile" is no longer one artifact and
# HF model revisions move, so a branch name records nothing: FVE, Delta_K and
# every Stage 3 number are incomparable across a silent change of either.
PROVENANCE_FIELDS = (
    "model_name",
    "model_revision",
    "dataset",
    "dataset_config",
    "dataset_revision",
    "split",
)

_COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")


def check_provenance(record: dict, resolve: bool = True) -> dict:
    """Every :data:`PROVENANCE_FIELDS` entry is present, non-empty, and each
    revision is a commit sha -- not ``main``, which moves (#45).

    With ``resolve``, the two shas are re-resolved against the Hub and must come
    back as themselves (the ticket's known answer).  No outbound internet on a
    compute node, so a failure to reach the Hub is reported and skipped, never
    turned into a pass or a failure of the cache.
    """
    missing = [k for k in PROVENANCE_FIELDS if not str(record.get(k, "")).strip()]
    if missing:
        raise ValueError(
            f"provenance is incomplete: {missing} missing or empty. A cache without a "
            "pinned dataset and model revision cannot be compared against another run "
            "(#45); rebuild it with the current `python -m stsae.cache_acts`."
        )
    moving = {k: record[k] for k in ("model_revision", "dataset_revision")
              if not _COMMIT_SHA.match(str(record[k]))}
    if moving:
        raise ValueError(
            f"provenance names a moving revision, not a commit sha: {moving}. "
            "cache_acts resolves --model-revision / --dataset-revision to shas up front; "
            "a branch name points at different artifacts on different days (#45)."
        )
    print(f"ok    provenance {record['model_name']}@{record['model_revision'][:8]} "
          f"L{record.get('layer')}, {record['dataset']}:{record['dataset_config']}"
          f"@{record['dataset_revision'][:8]} split={record['split']}")
    if resolve:
        _resolve_provenance(record)
    return record


def _resolve_provenance(record: dict) -> None:
    """Ask the Hub for each pinned sha and check it resolves to itself."""
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        got = {
            "model_revision": api.model_info(record["model_name"], revision=record["model_revision"]).sha,
            "dataset_revision": api.dataset_info(record["dataset"], revision=record["dataset_revision"]).sha,
        }
    except Exception as exc:  # offline compute node, or the repo is gone
        print(f"skip  could not re-resolve the pinned revisions ({type(exc).__name__}: {exc}); "
              "run --verify from a login node to check them")
        return
    drifted = {k: (record[k], v) for k, v in got.items() if v != record[k]}
    if drifted:
        raise ValueError(
            f"a pinned revision no longer resolves to itself: {drifted} (recorded, re-resolved). "
            "The repo was force-pushed or the sha was edited by hand (#45)."
        )
    print("ok    both pinned revisions re-resolve to themselves on the Hub")


def assert_provenance_matches(meta: "CacheMeta", pinned: dict, where: str = "") -> None:
    """Refuse a cache whose provenance differs from what the run config pins.

    Only the fields the config actually names are compared, so an unpinned run
    (every field null) loads any cache -- but a run that names a revision never
    silently trains on another one.  The message names both values (#45).
    """
    prov = meta.provenance()
    bad = {k: (pinned[k], prov.get(k, "")) for k in PINNABLE_FIELDS
           if pinned.get(k) and str(pinned[k]) != str(prov.get(k, ""))}
    if bad:
        lines = [f"{k}: config pins {want!r}, cache has {got!r}" for k, (want, got) in bad.items()]
        raise ValueError(
            f"{where or 'cache'}: provenance mismatch, refusing to load:\n  " + "\n  ".join(lines)
            + "\nThese are different activations, so the run's numbers would not be comparable "
              "to any other run's (#45). Point data.root at the matching cache, or clear the "
              "pin in the config if the change was intended."
        )


# --------------------------------------------------- x_s = c * h_{s+1}  (#25)

X_NORM_TOL = 0.02  # E||x||_2 must land within 2% of sqrt(d); the sink is ~3.5% of it


def fixed_scale_c(d_model: int, mean_norm: float) -> float:
    """``c = sqrt(d) / E||h_p||_2``, the one place the scale is computed.

    ``mean_norm`` is measured over the positions that survive the sink drop
    (``p >= 1``) -- measuring it over the sink too would bias ``c`` low by the
    sink's share of the mean, and then every loader would read 3-4% short of
    the target it is checked against.
    """
    return math.sqrt(d_model) / mean_norm if mean_norm > 0 else 1.0


# The fixed c for the committed fixture (tests/fixtures/tiny_acts.npz, d=128),
# measured once over p >= 1 and pasted here rather than re-derived per run:
#
#     python -c "import numpy as np, math; a = np.load('tests/fixtures/tiny_acts.npz')['acts'][:, 1:].astype('float32'); \
#                print(math.sqrt(a.shape[-1]) / np.linalg.norm(a, axis=-1).mean())"
#
# A per-run estimate would make two runs over the same data see different x,
# and the K=1 identity gate would drift with the batch it happened to see
# (PLAN.md 3.3, choice 1).  The cluster's counterpart is ``CacheMeta.scale``:
# one number per cache, written at cache time, never recomputed by a loader.
FIXTURE_SCALE_C = 7.580696


class XConvention:
    """``x_s = c * h_{s+1}``: the sink drop and the fixed scale, in one place
    for all three loaders (PLAN.md 3.3, #25).

    Position 0's norm is ~10x every other position; left in, it dominates the
    reconstruction loss and every variance-based metric.  ``c`` is a constant,
    not a per-batch normalisation, so that "kernels have unit norm and the
    model learns each code's strength" stays coherent.

    The two settings are checked against each other on the first batch: a
    loader that keeps the sink while using the standard ``c`` reads ~3.5% above
    ``sqrt(d)``, which is a silently different ``x`` for every downstream
    number, so it is an error here rather than a worse run later.
    """

    def __init__(self, scale: float, drop_sink: bool, d_model: int, context: str = ""):
        self.scale = float(scale)
        self.drop_sink = bool(drop_sink)
        self.d_model = int(d_model)
        self.context = context
        self.checked = False

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        x = h[:, 1:] if self.drop_sink else h
        x = x * self.scale
        if not self.checked:
            self.checked = True
            self.check(x)
        return x

    def check(self, x: torch.Tensor) -> float:
        """``E||x||_2 == sqrt(d)`` within :data:`X_NORM_TOL`, or raise."""
        got = float(x.float().norm(dim=-1).mean())
        want = math.sqrt(self.d_model)
        rel = abs(got - want) / want
        if rel > X_NORM_TOL:
            where = f"{self.context}: " if self.context else ""
            raise ValueError(
                f"{where}E||x||_2 = {got:.3f} is {rel:.1%} off the target sqrt(d) = {want:.3f} "
                f"(> {X_NORM_TOL:.0%}) with scale_c={self.scale:g}, drop_sink={self.drop_sink}. "
                "The scale and the sink drop disagree: c is measured over p >= 1, so keeping "
                "the sink (drop_sink: false) inflates the mean norm, and a c from another "
                "model or layer misses it outright (PLAN.md 3.3, #25)."
            )
        return rel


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
    model_revision: str = "main",
    dataset_revision: str = "main",
    dataset_config: str = "",
    text_path: str | None = None,
) -> CacheMeta:
    """Run the LM over Pile windows and write residual-stream shards.

    ``shard_range`` lets a SLURM array split the work; each task writes a
    disjoint set of shard files and only task 0 writes ``meta.json``.  The two
    revisions are resolved to commit shas up front and both loading and the
    manifest use the sha, so what is recorded is what ran.
    """
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM

    from .windows import DEFAULT_DATASET, stream_windows

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    n_windows = n_tokens // window_len
    n_shards = math.ceil(n_windows / windows_per_shard)
    lo, hi = shard_range if shard_range is not None else (0, n_shards)

    if text_path is None:
        api = HfApi()
        model_sha = api.model_info(model_name, revision=model_revision).sha
        dataset_sha = api.dataset_info(DEFAULT_DATASET, revision=dataset_revision).sha
    else:
        if (lo, hi) != (0, n_shards):
            raise ValueError("A staged JSONL cache must be built in one task")
        if not all(_COMMIT_SHA.fullmatch(rev) for rev in (model_revision, dataset_revision)):
            raise ValueError("A staged JSONL cache requires pinned model and dataset commit SHAs")
        model_sha, dataset_sha = model_revision, dataset_revision

    model = AutoModelForCausalLM.from_pretrained(model_name, revision=model_sha, torch_dtype=torch.bfloat16).to(device).eval()
    d_model = model.config.hidden_size

    stream = stream_windows(model_name, window_len=window_len, max_windows=n_windows, seed=seed,
                            model_revision=model_sha, dataset_revision=dataset_sha,
                            dataset_config=dataset_config, text_path=text_path)

    sq_sum, n_vec = 0.0, 0
    buf: list[torch.Tensor] = []
    shard_i = 0
    written = 0
    seen = 0
    batch: list[torch.Tensor] = []

    def flush_batch() -> None:
        nonlocal sq_sum, n_vec
        if not batch:
            return
        ids = torch.stack(batch).to(device)
        out = model(ids, output_hidden_states=True)
        acts = out.hidden_states[layer].to(torch.bfloat16).cpu()  # [B, L, d]
        # c is the scale of x, and x has no sink, so the mean norm it comes from
        # must not include position 0 either (#25).
        sq_sum += float(acts[:, 1:].float().norm(dim=-1).sum())
        n_vec += acts.shape[0] * (acts.shape[1] - 1)
        buf.extend(acts.unbind(0))
        batch.clear()

    for seen, window in enumerate(stream, 1):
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

    if text_path is not None and seen != n_windows:
        raise ValueError(f"{text_path}: too little text for {n_windows * window_len:,} tokens")

    mean_norm = sq_sum / max(n_vec, 1)
    meta = CacheMeta(
        model_name=model_name,
        layer=layer,
        window_len=window_len,
        d_model=d_model,
        n_windows=n_windows,
        n_shards=n_shards,
        scale=fixed_scale_c(d_model, mean_norm),
        n_tokens=n_windows * window_len,
        model_revision=model_sha,
        dataset=DEFAULT_DATASET,
        # The config name is part of the dataset's identity, so record the one
        # that was actually loaded rather than the empty default (#45).
        dataset_config="local-jsonl" if text_path is not None else dataset_config or "default",
        dataset_revision=dataset_sha,
        split="train",
        command=list(sys.argv),
    )
    if lo == 0:
        meta.save(root)
    print(f"wrote {written} shards to {root} (shards {lo}..{min(hi, n_shards) - 1})")
    return meta


# ------------------------------------------------------------ manifest / verify

MANIFEST = "manifest.json"
_FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "tiny_acts.npz"


def build_manifest(root: str | Path) -> dict:
    """``meta.json`` plus size and sha256 of every shard -> ``manifest.json``.

    Run once after every array task has finished; an incomplete cache is refused.
    """
    root = Path(root)
    meta = CacheMeta.load(root)
    missing = [shard_path(root, i).name for i in range(meta.n_shards) if not shard_path(root, i).exists()]
    if missing:
        raise FileNotFoundError(f"{root}: {len(missing)}/{meta.n_shards} shards missing, e.g. {missing[:3]}")
    shards = {p.name: {"bytes": p.stat().st_size, "sha256": compute_file_sha256(p)}
              for p in sorted(root.glob("shard_*.safetensors"))}
    manifest = {**asdict(meta), "shards": shards}
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2))
    print(f"wrote {root / MANIFEST}: {len(shards)} shards, {sum(v['bytes'] for v in shards.values()) / 1e9:.1f} GB")
    return manifest


def verify_cache(root: str | Path, fixture: str | Path | None = None, seed: int = 0,
                 resolve: bool = True) -> None:
    """The #3 and #45 gate.  Every shard must match its manifest size and sha256 -- a
    truncated shard fails here, by name, before any loader touches it -- the
    pinned dataset and model revisions must be commit shas that still resolve to
    themselves -- and a random shard's mean activation norm is printed next to
    the fixture's and must agree within 5% when the fixture is the same model
    and layer.
    """
    root = Path(root)
    manifest = json.loads((root / MANIFEST).read_text())
    problems = []
    for name, want in manifest["shards"].items():
        p = root / name
        if not p.exists():
            problems.append(f"{name}: missing")
        elif p.stat().st_size != want["bytes"]:
            problems.append(f"{name}: {p.stat().st_size} bytes, manifest says {want['bytes']} (truncated or rewritten)")
        elif (got := compute_file_sha256(p)) != want["sha256"]:
            problems.append(f"{name}: sha256 {got[:12]}... != manifest {want['sha256'][:12]}...")
    extra = sorted(p.name for p in root.glob("shard_*.safetensors") if p.name not in manifest["shards"])
    if extra:
        problems.append(f"{len(extra)} shard(s) not in the manifest, e.g. {extra[:3]}")
    if problems:
        raise ValueError(f"{root}: cache does not match {MANIFEST}:\n  " + "\n  ".join(problems))
    print(f"ok    {len(manifest['shards'])} shards match {MANIFEST}")
    check_provenance(manifest, resolve=resolve)

    name = random.Random(seed).choice(sorted(manifest["shards"]))
    cache_norm = float(load_file(str(root / name))["acts"].float().norm(dim=-1).mean())
    print(f"mean ||x|| over all positions:  cache {name} {cache_norm:.3f}", end="")
    if fixture is None:
        print("   (no fixture given; norm comparison skipped)")
        return
    fx = load_fixture(fixture)
    fx_norm = float(fx["acts"].norm(dim=-1).mean())
    print(f"   fixture {fx_norm:.3f} ({fx['model']} L{fx['layer']})")
    if (fx["model"], fx["layer"]) != (manifest["model_name"], manifest["layer"]):
        print("skip  norm comparison needs a fixture from the same model and layer "
              "-- regenerate it with `python scripts/make_fixture.py` (real activations)")
        return
    rel = abs(cache_norm - fx_norm) / fx_norm
    if rel > 0.05:
        raise ValueError(f"{name}: mean norm {cache_norm:.3f} is {rel:.1%} off the fixture's {fx_norm:.3f} (> 5%)")
    print(f"ok    mean norm within {rel:.1%} of the fixture")


def main() -> None:
    ap = argparse.ArgumentParser(prog="stsae.data.activations")
    ap.add_argument("root")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--manifest", action="store_true", help="hash every shard into manifest.json (after all cache tasks finish)")
    g.add_argument("--verify", action="store_true", help="the #3 gate: shards vs manifest, mean norm vs the fixture")
    ap.add_argument("--fixture", default=str(_FIXTURE))
    ap.add_argument("--seed", type=int, default=0, help="which shard the norm check samples")
    ap.add_argument("--no-resolve", action="store_true",
                    help="skip re-resolving the pinned revisions against the Hub (offline node)")
    args = ap.parse_args()
    if args.manifest:
        build_manifest(args.root)
    else:
        verify_cache(args.root, fixture=args.fixture if Path(args.fixture).exists() else None,
                     seed=args.seed, resolve=not args.no_resolve)


# ---------------------------------------------------------------------- read


def permute_within_windows(x: torch.Tensor, gen: torch.Generator, start: int = 0) -> torch.Tensor:
    """Independently permute positions ``start..L-1`` of every window in ``x [B, L, d]``; windows are never mixed.

    The only deliberate violation of "windows, not tokens" (CLAUDE.md): it exists for the epiplexity comparison (#16),
    where it removes token order while keeping each window's set of vectors.  ``start`` should be ``K - 1``, the first
    position the loss scores (the burn-in is excluded from the loss), so that both orderings score exactly the same vectors
    at every step; positions before it are left in place.  ``gen`` is separate from the loader's own RNG on purpose, so the
    stream of windows is identical with and without the flag.
    """
    tail = x[:, start:]
    idx = torch.argsort(torch.rand(tail.shape[0], tail.shape[1], generator=gen), dim=1).to(x.device)
    return torch.cat([x[:, :start], tail.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))], dim=1)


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
        scale: float | None = None,
        drop_sink: bool = True,
        pinned: dict | None = None,
        shuffle_tokens: bool = False,
        shuffle_from: int = 0,
        perm_seed: int | None = None,   # shuffle generator seed; default seed (C3 varies it with the window stream fixed)
    ):
        self.root = Path(root)
        self.meta = CacheMeta.load(self.root)
        # Before anything is read: the revisions this run's config names must be
        # the ones the cache was built from (#45).
        assert_provenance_matches(self.meta, pinned or {}, where=str(root))
        self.provenance = self.meta.provenance()
        # scale_c: null in the config -> the one value measured at cache time.
        self.x = XConvention(self.meta.scale if scale is None else scale, drop_sink,
                             self.meta.d_model, context=str(root))
        self.batch_size = batch_size
        self.shuffle_buffer = shuffle_buffer
        self.device = device
        self.dtype = dtype
        self.rng = random.Random(seed)
        self.shuffle_tokens = shuffle_tokens
        self.shuffle_from = shuffle_from
        self.perm_gen = torch.Generator().manual_seed((seed if perm_seed is None else perm_seed) + 1_000_003)   # never touches self.rng
        self.shards = sorted(self.root.glob("shard_*.safetensors"))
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
        h = torch.stack(chunk).to(self.device, dtype=self.dtype, non_blocking=True)
        x = self.x(h)                   # the sink drop and the fixed scale c (#25)
        if self.shuffle_tokens:
            x = permute_within_windows(x, self.perm_gen, self.shuffle_from)   # after the sink drop, so the sink vector stays out
        return x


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
        scale: float | None = None,
        drop_sink: bool = True,
    ):
        from transformers import AutoModelForCausalLM

        from .windows import stream_windows

        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()
        self.layer = layer
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype
        self.d_model = self.model.config.hidden_size
        if scale is None:
            raise ValueError(
                "onthefly has no cache statistics to read c from: pass data.scale_c "
                "explicitly (the value from the cache for this model and layer). "
                "Re-estimating it per run would make two runs see different x (#25)."
            )
        self.x = XConvention(scale, drop_sink, self.d_model, context=f"{model_name} L{layer}")
        # No cache to pin against here, so what this path can record is the model
        # it loaded.
        # shortcut: onthefly provenance names the model but no resolved sha and no
        # dataset revision, upgrade when the Gemma stretch (#34) actually trains on it.
        self.provenance = {"model_name": model_name}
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
                yield self.x(hs.to(self.dtype))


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
                 dtype: torch.dtype = torch.float32, scale: float | None = None,
                 drop_sink: bool = True, shuffle_tokens: bool = False, shuffle_from: int = 0,
                 perm_seed: int | None = None):
        self.acts = acts
        self.shuffle_tokens = shuffle_tokens
        self.shuffle_from = shuffle_from
        self.perm_gen = torch.Generator().manual_seed((seed if perm_seed is None else perm_seed) + 1_000_003)
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype
        self.d_model = acts.shape[-1]
        self.g = torch.Generator().manual_seed(seed)
        # scale_c: null -> the committed constant for the fixture, never a
        # per-run estimate off the tensor it happens to be given (#25).
        self.x = XConvention(FIXTURE_SCALE_C if scale is None else scale, drop_sink,
                             self.d_model, context="fixture")
        # The fixture is committed, not fetched: it has no Hub provenance to pin.
        self.provenance: dict = {}

    @property
    def scale(self) -> float:
        return self.x.scale

    def __iter__(self) -> Iterator[torch.Tensor]:
        n = self.acts.shape[0]
        while True:
            idx = torch.randperm(n, generator=self.g)
            for i in range(0, n - self.batch_size + 1, self.batch_size):
                h = self.acts[idx[i : i + self.batch_size]].to(self.device, dtype=self.dtype)
                x = self.x(h)
                yield permute_within_windows(x, self.perm_gen, self.shuffle_from) if self.shuffle_tokens else x


def build_loader(cfg: dict, device: str, seed: int = 0):
    """Dispatch on ``cfg['data']['kind']``: cached | onthefly | tensor."""
    dcfg = dict(cfg["data"])
    kind = dcfg.pop("kind", "cached")
    # The sink drop and the fixed scale c are properties of x, not of a loader,
    # so they are named once here for all three kinds (PLAN.md 3.3).
    dcfg["scale"] = dcfg.pop("scale_c", None)
    dcfg.setdefault("drop_sink", True)
    # data.pin travels as one dict, so adding a pinnable field does not touch
    # three loader signatures, and nothing collides with data.model_name (#45).
    # Only `cached` has a cache to check it against; the other kinds drop it.
    pinned = dict(dcfg.pop("pin", None) or {})
    # data.expect_d_model (#34): a second model's config must not silently train
    # on the first model's activations. d comes from the data, so a config that
    # names the wrong model is otherwise a run that trains fine and is not
    # comparable to anything. Checked for all three kinds, in this one place.
    expect_d_model = dcfg.pop("expect_d_model", None)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    if kind == "cached":
        layer = dcfg.pop("layer", None)
        loader = CachedShardLoader(seed=seed, device=device, dtype=dtype, pinned=pinned, **dcfg)
        if layer is not None and layer != loader.meta.layer:
            raise ValueError(f"data.layer={layer} differs from the cache layer {loader.meta.layer}")
    elif kind == "onthefly":
        loader = OnTheFlyLoader(seed=seed, device=device, dtype=dtype, **dcfg)
    elif kind == "tensor":
        acts = torch.load(dcfg.pop("path"), map_location="cpu")
        loader = TensorLoader(acts, seed=seed, device=device, dtype=dtype, **dcfg)
    else:
        raise ValueError(f"unknown data kind {kind!r}")
    if expect_d_model is not None and loader.d_model != expect_d_model:
        raise ValueError(
            f"data.expect_d_model={expect_d_model} but the {kind} source has "
            f"d_model={loader.d_model}: this config and this activation source are for "
            f"different models (#34)"
        )
    return loader


if __name__ == "__main__":
    main()
