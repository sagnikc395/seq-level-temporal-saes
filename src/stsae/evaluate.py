"""``python -m stsae.evaluate`` -- core metrics, motif taxonomy and temporal-use diagnostics.

Reads and writes only the frozen ``results/<run_id>/`` schema (PLAN.md 6.1), so
it works identically against real runs and the committed dummy directory.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import torch

from .data.activations import CachedShardLoader
from .eval.core import dictionary_stability, evaluate, load_run, write_metrics
from .eval.motifs import taxonomy
from .eval.temporal_use import report_temporal_use


def _runs(results_root: Path, only: list[str] | None) -> list[Path]:
    dirs = [p for p in sorted(results_root.iterdir()) if (p / "dictionary.safetensors").exists()]
    if only:
        wanted = set(only)
        dirs = [p for p in dirs if p.name in wanted]
    return dirs


def main() -> None:
    ap = argparse.ArgumentParser(prog="stsae.evaluate")
    ap.add_argument("--results", required=True)
    ap.add_argument("--acts", default=None, help="activation cache root; omit for motifs-only")
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--n-batches", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--temporal-use", action="store_true", help="write Stage 3 temporal-use diagnostics")
    ap.add_argument("--first-checkpoint", action="store_true",
                    help="report temporal use from the earliest available checkpoint of each run")
    ap.add_argument("--ckpt-dir", type=Path, help="external checkpoint directory for one selected run")
    ap.add_argument("--skip-downstream", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    results_root = Path(args.results)
    if args.ckpt_dir is not None and (not args.first_checkpoint or len(args.runs or []) != 1):
        ap.error("--ckpt-dir requires --first-checkpoint and exactly one run in --runs")
    if args.temporal_use or args.first_checkpoint:
        try:
            passed = report_temporal_use(
                results_root, args.runs, first_checkpoint=args.first_checkpoint,
                checkpoint_dir=args.ckpt_dir,
            )
        except ValueError as exc:
            ap.error(str(exc))
        if not passed:
            raise SystemExit(1)
        return

    by_family: dict[tuple, list[tuple[int, Path, torch.Tensor]]] = {}

    for run_dir in _runs(results_root, args.runs):
        try:
            model, cfg = load_run(run_dir, device=args.device)
        except Exception:
            print(f"[skip] {run_dir.name}\n{traceback.format_exc()}")
            continue

        metrics: dict = {}
        if args.acts:
            loader = CachedShardLoader(
                args.acts, batch_size=args.batch_size, device=args.device,
                dtype=torch.float32, seed=1234,
            )
            # The write budget is a hard gate here too, except for the one
            # grid block that sweeps k off-budget on purpose (#27).
            acct = cfg.get("accounting", {})
            enforced = bool(acct.get("enforce_write_budget", True))
            metrics.update(evaluate(
                model, loader, n_batches=args.n_batches,
                write_target=float(acct.get("effective_l0_target", 20)) if enforced else None,
                write_tol=float(acct.get("write_tolerance", 0.1)),
            ))
        kernels = model.kernels()
        metrics.update(taxonomy(kernels))

        if args.acts and not args.skip_downstream:
            metrics.update(_downstream(args, model))

        write_metrics(run_dir, metrics)
        print(f"[ok] {run_dir.name}: {json.dumps(metrics)}")

        key = (cfg["arm"], cfg["model"].get("kernel_width", 1), cfg["model"]["n_atoms"], cfg["model"]["k"])
        by_family.setdefault(key, []).append((cfg.get("seed", 0), run_dir, kernels.cpu()))

    # Cross-seed dictionary stability, once per (arm, K, M, k) family.  Averaged
    # over ordered pairs: dictionary_stability is asymmetric.
    for key, entries in by_family.items():
        if len(entries) < 2:
            continue
        entries.sort(key=lambda e: e[0])
        sims = [
            dictionary_stability(a, b)
            for i, (_, _, a) in enumerate(entries)
            for j, (_, _, b) in enumerate(entries)
            if i != j
        ]
        stability = sum(sims) / len(sims)
        for _, run_dir, _ in entries:
            write_metrics(run_dir, {"cross_seed_stability": stability})
        print(f"[stability] {key}: {stability:.4f}")


def _downstream(args, model) -> dict:
    """Loss recovered / KL under reconstruction-patching. Needs the LM."""
    from transformers import AutoModelForCausalLM

    from .data.activations import CacheMeta
    from .data.windows import stream_windows
    from .eval.core import loss_recovered

    try:
        lm = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(args.device).eval()
        meta = CacheMeta.load(Path(args.acts))
        windows = [torch.from_numpy(w).long() for _, w in zip(range(8), stream_windows(args.model, seed=999))]
        ids = torch.stack(windows).to(args.device)
        return loss_recovered(lm, ids, args.layer, model, scale=meta.scale)
    except Exception:
        print(f"[warn] downstream metrics failed:\n{traceback.format_exc()}")
        return {}


if __name__ == "__main__":
    main()
