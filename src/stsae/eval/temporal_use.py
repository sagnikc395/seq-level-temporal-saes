"""Report lag differences and motif collapse from Stage 3 dictionaries."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor

from ..train.loop import checkpoint_step, checkpoints
from .motifs import effective_duration, energy_profile, log_onset, taxonomy

FIELDS = (
    "run_id", "step", "motif_frac_onset", "effective_duration_mean",
    "participation_ratio_mean", "across_lag_cosine_median",
)


def across_lag_cosine_median(kernels: Tensor) -> float | None:
    """Pool signed cosines from distinct, nonzero slices of the same atom."""
    width = kernels.shape[1]
    row, col = torch.triu_indices(width, width, offset=1, device=kernels.device)
    norms = kernels.norm(dim=-1)
    valid = (norms[:, row] > 0) & (norms[:, col] > 0)
    if not valid.any():
        return None
    unit = kernels / torch.where(norms > 0, norms, 1).unsqueeze(-1)
    cosine = (unit @ unit.transpose(1, 2))[:, row, col][valid].clamp(-1, 1)
    return float(cosine.quantile(0.5))


def _write_histogram(durations: dict[int, list[Tensor]], path: Path) -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6, 2.5 * len(durations)), layout="constrained")
    axes = fig.subplots(len(durations), 1, squeeze=False)
    for ax, (width, groups) in zip(axes[:, 0], sorted(durations.items())):
        values = torch.cat(groups)
        ax.hist(values.clamp(1, width).numpy(), bins=20 if width > 1 else 1,
                range=(1, width) if width > 1 else (0.5, 1.5))
        ax.set(title=f"K = {width} ({len(values):,} kernels)",
               xlabel="Effective duration (lags)", ylabel="Kernels")
    fig.savefig(path, dpi=150)


def report_temporal_use(
    results: Path, runs: list[str] | None, *, first_checkpoint: bool,
    checkpoint_dir: Path | None,
) -> bool:
    """Write one row per evaluated run and return whether the onset gate passed."""
    run_dirs = [results / name for name in dict.fromkeys(runs)] if runs else sorted(results.iterdir())
    sources: list[tuple[Path, Path]] = []
    for run_dir in run_dirs:
        if runs and not run_dir.is_dir():
            raise ValueError(f"run directory does not exist: {run_dir}")
        if first_checkpoint:
            available = checkpoints(checkpoint_dir or run_dir / "ckpt")
            if available:
                sources.append((run_dir, available[0]))
            elif runs:
                raise ValueError(f"{run_dir.name}: no ckpt/step_*.pt files found")
        else:
            path = run_dir / "dictionary.safetensors"
            if path.is_file():
                sources.append((run_dir, path))
            elif runs:
                raise ValueError(f"{run_dir.name}: no dictionary.safetensors found")
    if not sources:
        source = "checkpoints" if first_checkpoint else "finished dictionaries"
        raise ValueError(f"no {source} found under {results}")
    if not runs:
        sources = [source for source in sources if not source[0].name.startswith("dummy-")] or sources

    durations: dict[int, list[Tensor]] = defaultdict(list)
    rows = []
    passed = True
    for run_dir, path in sources:
        step = None
        if first_checkpoint:
            step = checkpoint_step(path)
            decoder = torch.load(path, map_location="cpu", weights_only=True)["model"]["W_dec"]
            # In the state dict Conv weights are [M,d,K] and token-local weights are [M,d].
            kernels = decoder.transpose(1, 2) if decoder.ndim == 3 else decoder.unsqueeze(1)
        else:
            with safe_open(path, framework="pt") as dictionary:
                kernels = dictionary.get_tensor("W_dec")
            metrics = run_dir / "metrics.json"
            if metrics.is_file():
                step = json.loads(metrics.read_text()).get("step")
        kernels = kernels.float()
        width = kernels.shape[1]
        motifs = taxonomy(kernels)
        if log_onset(run_dir.name, step, width, motifs["motif_frac_onset"]):
            passed = False
        durations[width].append(effective_duration(energy_profile(kernels)))
        rows.append({
            "run_id": run_dir.name,
            "step": step,
            "motif_frac_onset": motifs["motif_frac_onset"],
            "effective_duration_mean": motifs["effective_duration_mean"],
            "participation_ratio_mean": motifs["participation_ratio_mean"],
            "across_lag_cosine_median": across_lag_cosine_median(kernels),
        })

    out = results / "stage3"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "temporal_use.csv"
    figure_path = out / "effective_duration.png"
    _write_histogram(durations, figure_path)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {csv_path} and {figure_path}")
    return passed
