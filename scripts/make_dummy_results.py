"""Write a hand-made, schema-valid dummy run under ``tests/fixtures/results/`` so
``analysis/make_tables.py`` can be built and tested without a real run (PLAN.md 6.1).

These live outside ``results/`` on purpose: that tree holds measured numbers only."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


def write(run_id: str, arm: str, kw: int, n_atoms: int, k: int, seed: int, d_model: int = 768) -> None:
    out = ROOT / "tests" / "fixtures" / "results" / run_id
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "arm": arm,
        "seed": seed,
        "window_len": 256,
        "model": {"kernel_width": kw, "n_atoms": n_atoms, "k": k, "causal": True},
        "train": {"total_tokens": 150_000_000, "lr": 3e-4, "batch_size": 16},
        "data": {"kind": "cached", "root": "DUMMY"},
    }
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    g = torch.Generator().manual_seed(seed * 1000 + kw)
    w = torch.randn(n_atoms, kw, d_model, generator=g)
    w = w / w.flatten(1).norm(dim=1)[:, None, None]
    save_file(
        {
            "W_enc": w.permute(0, 2, 1).contiguous().clone(),
            "W_dec": w.clone(),
            "b_enc": torch.zeros(n_atoms),
            "b_dec": torch.zeros(d_model),
            "threshold": torch.tensor(0.1),
        },
        str(out / "dictionary.safetensors"),
        metadata={"seed": str(seed), "git_sha": "dummy", "arm": arm},
    )
    (out / "metrics.json").write_text(
        json.dumps(
            {
                "run_id": run_id, "arm": arm, "kernel_width": kw, "n_atoms": n_atoms, "k": k, "seed": seed,
                "fve": 0.0, "cos_sim": 0.0, "trace_l0": float(k), "effective_l0": float(k * kw),
                "frac_alive": 0.0, "smoothness": 0.0, "loss_recovered": 0.0, "kl": 0.0,
                # The position set the numbers above are measured on (#26): the
                # same G for every arm and every K, L=256 minus the sink.
                "burn_in": 14, "n_positions_G": 241,
                "git_sha": "dummy", "DUMMY": True,
            },
            indent=2,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    write("dummy-batchtopk-K1-M512-k20-s0", "batchtopk", 1, 512, 20, 0)
    write("dummy-conv-K4-M128-k5-s0", "conv", 4, 128, 5, 0)
