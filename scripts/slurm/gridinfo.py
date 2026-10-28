#!/usr/bin/env python
"""One place that knows what a grid index *is*: selector -> rows -> state.

`configs/grid.yaml` is append-only and the row index is the SLURM array id, so
every launcher and every status report has to agree on that mapping.  Rather
than reimplement `expand_grid` in bash, the launchers call this.

    python scripts/slurm/gridinfo.py                          # status table
    python scripts/slurm/gridinfo.py --select headline        # one block
    python scripts/slurm/gridinfo.py --select headline --indices
    python scripts/slurm/gridinfo.py --select all --todo --indices
    python scripts/slurm/gridinfo.py --tsv

`--indices` prints a slurm array spec ("6-17", "0-5,18,20-22") and nothing
else, so a launcher can do:

    ARRAY=$(python scripts/slurm/gridinfo.py --select headline --todo --indices)

States: done (metrics.json has a real fve), running / pending (from squeue),
partial (a log exists with progress but the run did not finish), todo.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

try:
    import yaml
    from stsae.train.config import expand_grid, load_config, run_id as make_run_id
except ImportError as exc:  # pragma: no cover - a login node without the venv
    sys.exit(f"cannot import stsae ({exc}).\nRun  source env.sh  first, or  uv sync --extra dev.")

# Short aliases for the block names in configs/grid.yaml, so a launcher can say
# `headline` instead of `conv_headline`.
ALIASES = {
    "headline": "conv_headline",
    "pareto": "conv_pareto",
    "featmatch": "conv_feature_matched",
    "feature_matched": "conv_feature_matched",
    "tied": "conv_tied",
}


def rows(config: Path, grid: Path) -> list[dict]:
    """Every grid row, fully resolved, in index order."""
    raw = expand_grid(yaml.safe_load(grid.read_text()))
    out = []
    for i, _ in enumerate(raw):
        cfg = load_config(config, grid=grid, index=i)
        out.append(
            {
                "index": i,
                "block": raw[i].get("_block", "runs"),
                "run_id": make_run_id(cfg),
                "arm": cfg["arm"],
                "K": cfg["model"]["kernel_width"],
                "M": cfg["model"]["n_atoms"],
                "k": cfg["model"]["k"],
                "seed": cfg.get("seed", 0),
            }
        )
    return out


def select(all_rows: list[dict], selectors: list[str]) -> list[dict]:
    """Resolve block names, aliases, bare indices and `lo-hi` ranges."""
    if not selectors or selectors == ["all"]:
        return list(all_rows)
    keep: set[int] = set()
    known = {r["block"] for r in all_rows}
    for sel in selectors:
        name = ALIASES.get(sel, sel)
        if name in known:
            keep |= {r["index"] for r in all_rows if r["block"] == name}
        elif re.fullmatch(r"\d+", sel):
            keep.add(int(sel))
        elif (m := re.fullmatch(r"(\d+)-(\d+)", sel)):
            keep |= set(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            sys.exit(
                f"!! '{sel}' is not a block, an index or a range.\n"
                f"   blocks: {', '.join(sorted(known))}\n"
                f"   aliases: {', '.join(sorted(ALIASES))}"
            )
    bad = keep - {r["index"] for r in all_rows}
    if bad:
        sys.exit(f"!! index out of range for this grid (0..{len(all_rows) - 1}): {sorted(bad)}")
    return [r for r in all_rows if r["index"] in keep]


# ----------------------------------------------------------------- live state


def squeue_tasks(job_name: str) -> dict[int, str]:
    """Array task id -> slurm state, for our training jobs only.

    squeue renders a pending array as `12345_[18-32%8]` and a running element
    as `12345_19`, so both forms have to be parsed.
    """
    try:
        out = subprocess.run(
            ["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i|%j|%T"],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except (FileNotFoundError, subprocess.SubprocessError):
        return {}  # not on a login node; the table just omits live state
    tasks: dict[int, str] = {}
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) != 3 or job_name not in parts[1]:
            continue
        jid, _, state = parts
        if "_" not in jid:
            continue
        spec = jid.split("_", 1)[1].strip("[]").split("%")[0]
        for chunk in spec.split(","):
            if re.fullmatch(r"\d+", chunk):
                tasks[int(chunk)] = state
            elif m := re.fullmatch(r"(\d+)-(\d+)", chunk):
                for t in range(int(m.group(1)), int(m.group(2)) + 1):
                    tasks[t] = state
    return tasks


def finished(results_root: Path, run_id: str) -> dict | None:
    """The run's metrics, if it really finished (a dummy row does not count)."""
    path = results_root / run_id / "metrics.json"
    if not path.exists():
        return None
    try:
        m = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if m.get("DUMMY") or not isinstance(m.get("fve"), (int, float)):
        return None
    return m


def log_progress(log_dir: Path, index: int) -> dict | None:
    """Last JSON line the training loop printed for this array task.

    `train/loop.py` logs one `json.dumps({...})` per `log_every` steps, so the
    last one is a free progress bar with no extra bookkeeping.
    """
    matches = sorted(glob.glob(str(log_dir / f"*_{index}.out")), key=os.path.getmtime)
    if not matches:
        return None
    try:
        lines = Path(matches[-1]).read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        line = line.strip()
        if line.startswith("{") and '"step"' in line:
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def compress(indices: list[int]) -> str:
    """[0,1,2,5,7,8] -> '0-2,5,7-8' -- a slurm --array spec."""
    if not indices:
        return ""
    out, lo, prev = [], indices[0], indices[0]
    for i in indices[1:] + [None]:
        if i is not None and i == prev + 1:
            prev = i
            continue
        out.append(str(lo) if lo == prev else f"{lo}-{prev}")
        if i is not None:
            lo = prev = i
    return ",".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(prog="gridinfo.py")
    ap.add_argument("--config", default=str(REPO / "configs" / "base.yaml"))
    ap.add_argument("--grid", default=str(REPO / "configs" / "grid.yaml"))
    ap.add_argument("--select", nargs="*", default=["all"], metavar="BLOCK|N|LO-HI")
    ap.add_argument("--results", default=os.environ.get("STSAE_RESULTS", "results"))
    ap.add_argument("--log-dir", default=os.environ.get("STSAE_TRAIN_LOGS", "logs/train"))
    ap.add_argument("--job-name", default="stsae-train")
    ap.add_argument("--todo", action="store_true", help="drop rows that are done, running or pending")
    ap.add_argument("--indices", action="store_true", help="print a slurm --array spec and nothing else")
    ap.add_argument("--tsv", action="store_true")
    ap.add_argument("--no-squeue", action="store_true")
    args = ap.parse_args()

    results_root = Path(args.results)
    chosen = select(rows(Path(args.config), Path(args.grid)), args.select)
    live = {} if args.no_squeue else squeue_tasks(args.job_name)

    for r in chosen:
        metrics = finished(results_root, r["run_id"])
        if metrics:
            r["state"] = "done"
            r["note"] = f"fve={metrics['fve']:.3f}"
        elif r["index"] in live:
            r["state"] = live[r["index"]].lower()
            prog = log_progress(Path(args.log_dir), r["index"])
            r["note"] = f"step {prog['step']} fve={prog.get('fve', 0):.3f}" if prog else ""
        else:
            prog = log_progress(Path(args.log_dir), r["index"])
            r["state"] = "partial" if prog else "todo"
            r["note"] = f"stopped at step {prog['step']}" if prog else ""

    if args.todo:
        chosen = [r for r in chosen if r["state"] in ("todo", "partial")]

    if args.indices:
        print(compress(sorted(r["index"] for r in chosen)))
        return

    cols = ("index", "block", "run_id", "arm", "K", "M", "k", "seed", "state", "note")
    if args.tsv:
        print("\t".join(cols))
        for r in chosen:
            print("\t".join(str(r[c]) for c in cols))
        return

    if not chosen:
        print("nothing selected")
        return
    width = {c: max(len(c), max(len(str(r[c])) for r in chosen)) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    print("  ".join("-" * width[c] for c in cols))
    for r in chosen:
        print("  ".join(str(r[c]).ljust(width[c]) for c in cols))
    tally: dict[str, int] = {}
    for r in chosen:
        tally[r["state"]] = tally.get(r["state"], 0) + 1
    print("\n" + "  ".join(f"{k}={v}" for k, v in sorted(tally.items())) + f"  total={len(chosen)}")
    if not live and not args.no_squeue:
        print("(no squeue output -- live state omitted)")


if __name__ == "__main__":
    main()
