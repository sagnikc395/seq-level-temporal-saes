"""Calibration caches for the epiplexity test (#16, amendment C1/C2).

Writes ordinary cache shards (same format, same CacheMeta) so the calibration runs go through the real loader and trainer.
  gauss   C1: iid N(0, I) rows rescaled to ||x|| = sqrt(d); no temporal structure at all.
  planted C2: real cached activations (times the cache scale c) plus planted K=8 motifs: 64 motifs, each 8 independent unit
          random directions scaled to lam*sqrt(d); each position starts a motif with probability 1/12; overlaps add.
Both are written with meta.scale = 1.0 (the scale is already applied), so the loader's `* scale` is a no-op.
The motifs live in the cache, i.e. BEFORE the loader's within-window shuffle, so the shuffled arm gets them scrambled.
shortcut: one planted cache per lambda shared by the 3 training seeds (not 3 independent plantings), upgrade if C2 variance matters.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from stsae.data.activations import CacheMeta, build_manifest, shard_path

K, N_MOTIFS, ONSET_P = 8, 64, 1 / 12


def plant_motifs(x: torch.Tensor, motifs: torch.Tensor, gen: torch.Generator, p: float = ONSET_P) -> torch.Tensor:
    """x [N, L, d] (already scaled) -> x + motifs started at Bernoulli(p) onsets; motifs [M, K, d]. Overlaps add."""
    n, ell, _ = x.shape
    onset = torch.rand(n, ell, generator=gen) < p
    mid = torch.randint(0, motifs.shape[0], (n, ell), generator=gen)
    out = x.clone()
    for j in range(motifs.shape[1]):
        contrib = motifs[mid, j] * onset[..., None]           # [N, L, d]: the j-th vector of the motif started at each onset
        out[:, j:] += contrib[:, : ell - j]
    return out


def make_motifs(d: int, lam: float, gen: torch.Generator) -> torch.Tensor:
    m = torch.randn(N_MOTIFS, K, d, generator=gen)
    return m / m.norm(dim=-1, keepdim=True) * (lam * math.sqrt(d))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["gauss", "planted"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=32000, help="2000 steps x 16 windows")
    ap.add_argument("--per-shard", type=int, default=4096)
    ap.add_argument("--src", help="planted: real cache dir")
    ap.add_argument("--lam", type=float, help="planted: motif strength (units of sqrt(d))")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(a.seed)
    if a.kind == "planted":
        src = Path(a.src); sm = CacheMeta.load(src); d, ell, c = sm.d_model, sm.window_len, sm.scale
        motifs = make_motifs(d, a.lam, gen)
    else:
        d, ell = 768, 256
    n_shards = math.ceil(a.windows / a.per_shard)
    for i in range(n_shards):
        n = min(a.per_shard, a.windows - i * a.per_shard)
        if a.kind == "gauss":
            x = torch.randn(n, ell, d, generator=gen)
            x = x / x.norm(dim=-1, keepdim=True) * math.sqrt(d)
        else:
            x = load_file(str(shard_path(src, i)))["acts"][:n].float() * c
            x = plant_motifs(x, motifs, gen)
        save_file({"acts": x.to(torch.bfloat16).contiguous()}, str(shard_path(out, i)))
        print(f"[calib] shard {i + 1}/{n_shards}", flush=True)
    CacheMeta(model_name=f"calib-{a.kind}", layer=8, window_len=ell, d_model=d, n_windows=a.windows, n_shards=n_shards,
              scale=1.0, n_tokens=a.windows * ell, command=[f"make_calib_cache {a.kind} lam={a.lam} seed={a.seed}"]).save(out)
    build_manifest(out)


if __name__ == "__main__":
    main()
