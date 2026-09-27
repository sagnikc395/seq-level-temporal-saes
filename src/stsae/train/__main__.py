"""``python -m stsae.train --config configs/base.yaml [--grid ... --index ...]``"""

from __future__ import annotations

import argparse
import os

from .config import load_config
from .loop import train


def main() -> None:
    ap = argparse.ArgumentParser(prog="stsae.train")
    ap.add_argument("--config", required=True)
    ap.add_argument("--grid", default=None, help="grid YAML; row selected by --index")
    ap.add_argument("--index", type=int, default=None, help="defaults to $SLURM_ARRAY_TASK_ID")
    ap.add_argument("--results", default=os.environ.get("STSAE_RESULTS", "results"))
    ap.add_argument("--ckpt-dir", default=os.environ.get("STSAE_CKPT"))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], dest="overrides", metavar="KEY=VALUE")
    args = ap.parse_args()

    index = args.index
    if index is None and args.grid and "SLURM_ARRAY_TASK_ID" in os.environ:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])

    cfg = load_config(args.config, grid=args.grid, index=index, overrides=args.overrides)
    train(cfg, results_root=args.results, ckpt_root=args.ckpt_dir, resume=not args.no_resume)


if __name__ == "__main__":
    main()
