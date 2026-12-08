"""``results/stage3/core.csv``: the Stage 3 comparison table (#31).

One row per ``(run_id, seed)``, read out of the frozen ``results/<run_id>/``
schema and nothing else, so this works identically on the cluster and against
the committed dummy directories.  The column set is frozen in
``results/SCHEMA.md`` and enforced by ``analysis/make_tables.py:SCHEMA``.

Three rules this file exists to keep:

- **A row is written only from measured numbers.** ``loss_recovered`` is kept
  only when its two baselines (``ce_clean``, ``ce_zero``) are in the run's
  ``metrics.json``, because loss recovered is a ratio against them and is
  meaningless -- and indistinguishable from an FVE-derived guess -- without
  them (#31's trap).  A run missing a required metric, or missing the
  inference threshold, is skipped **loudly**.
- **``ci_lo`` / ``ci_hi`` are the 95% interval of ``fve`` over seeds** within a
  ``(arm, K, M, k)`` family, Student-t with ``n - 1`` degrees of freedom.  A
  single-seed family leaves both cells empty rather than printing a point
  estimate twice.
- **``n_tests`` is the Stage 3 secondary family size** (K x arm,
  ``PREREGISTRATION.md`` 7.3) and is empty on the pre-registered primary
  configuration's rows.  Off-budget rows (the ``pareto`` block, which sweeps k
  on purpose) are descriptive: they carry no family size.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml
from safetensors import SafetensorError, safe_open

FIELDS = (
    "run_id", "arm", "kernel_width", "n_atoms", "k", "seed", "fve", "loss_recovered",
    "frac_alive", "trace_l0", "effective_l0", "measured_writes_mean", "motif_frac_onset",
    "ci_lo", "ci_hi", "n_tests", "git_sha",
)

# Without these a row cannot be read as a result at all.
REQUIRED = ("fve", "frac_alive", "trace_l0", "effective_l0", "measured_writes_mean")
# loss_recovered is a ratio against these two; see the module docstring.
LOSS_BASELINES = ("ce_clean", "ce_zero")

# The H4 configuration named in PREREGISTRATION.md 5: the headline Conv-SAE at
# K = 4.  Its rows are the primary comparison, so they are not BH-corrected.
PRIMARY_ARM, PRIMARY_K = "conv", 4

# Two-sided 95% Student-t quantiles by sample size; the project has no scipy and
# three seeds is the planned n, where the normal 1.96 understates the interval
# by a factor of two.
_T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}


def seed_ci(values: list[float]) -> tuple[float | None, float | None]:
    """95% t-interval of the mean over seeds; ``(None, None)`` below two seeds."""
    n = len(values)
    if n < 2:
        return None, None
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    half = _T95.get(n, 1.96) * (var / n) ** 0.5
    return mean - half, mean + half


def _has_threshold(run_dir: Path) -> bool:
    with safe_open(str(run_dir / "dictionary.safetensors"), framework="pt") as handle:
        return "threshold" in handle.keys()


def _row(run_dir: Path) -> dict | None:
    """One CSV row, or ``None`` after saying out loud why the run was skipped."""
    name = run_dir.name
    metrics = json.loads((run_dir / "metrics.json").read_text())
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())

    if metrics.get("DUMMY") or metrics.get("git_sha") in (None, "", "dummy", "unknown"):
        print(f"[skip] {name}: dummy or unprovenanced run -- not a paper row")
        return None
    if not _has_threshold(run_dir):
        print(f"[skip] {name}: dictionary.safetensors has no threshold tensor "
              f"-- inference is not the causal path (#28)")
        return None
    missing = [key for key in REQUIRED if not isinstance(metrics.get(key), (int, float))]
    if missing:
        print(f"[skip] {name}: metrics.json is missing {', '.join(missing)} "
              f"-- run `python -m stsae.evaluate --acts ...` first")
        return None
    if "loss_recovered" in metrics and any(b not in metrics for b in LOSS_BASELINES):
        print(f"[skip] {name}: loss_recovered without {', '.join(LOSS_BASELINES)} "
              f"-- the ratio's baselines must be recorded with it (#31)")
        return None

    model = cfg.get("model", {})
    row = {
        "run_id": metrics.get("run_id", name),
        "arm": cfg["arm"],
        "kernel_width": model.get("kernel_width", 1),
        "n_atoms": model["n_atoms"],
        "k": model["k"],
        "seed": cfg.get("seed", 0),
        "git_sha": metrics["git_sha"],
    }
    for key in ("fve", "loss_recovered", "frac_alive", "trace_l0", "effective_l0",
                "measured_writes_mean", "motif_frac_onset"):
        value = metrics.get(key)
        row[key] = value if isinstance(value, (int, float)) else None
    row["_on_budget"] = bool(cfg.get("accounting", {}).get("enforce_write_budget", True))
    return row


def write_core_csv(results: Path | str) -> Path:
    """Build ``<results>/stage3/core.csv`` from every schema-valid run under it.

    Always every run, never a subset: this is one table over all of them, and
    the seed intervals are only right when the whole family is in it.  Narrowing
    it to the runs just re-measured would delete the rest of the paper's table.
    """
    results = Path(results)
    rows = []
    for run_dir in sorted(p for p in results.iterdir() if p.is_dir()):
        if not ((run_dir / "metrics.json").is_file() and (run_dir / "config.yaml").is_file()
                and (run_dir / "dictionary.safetensors").is_file()):
            continue
        try:
            row = _row(run_dir)
        except (OSError, ValueError, KeyError, SafetensorError, yaml.YAMLError) as exc:
            # A preempted job can leave a half-written run behind; one of those
            # must not cost the table every other row.
            print(f"[skip] {run_dir.name}: unreadable run ({type(exc).__name__}: {exc})")
            continue
        if row is not None:
            rows.append(row)
    if not rows:
        raise ValueError(
            f"no schema-valid, measured run under {results}: nothing to write to stage3/core.csv"
        )

    # ci over seeds, within one (arm, K, M, k) family.
    families: dict[tuple, list[dict]] = {}
    for row in rows:
        families.setdefault(
            (row["arm"], row["kernel_width"], row["n_atoms"], row["k"]), []
        ).append(row)
    for family in families.values():
        lo, hi = seed_ci([r["fve"] for r in family])
        for row in family:
            row["ci_lo"], row["ci_hi"] = lo, hi

    # BH family size: the on-budget (K x arm) cells other than the primary one.
    secondary = {
        (r["arm"], r["kernel_width"])
        for r in rows
        if r["_on_budget"] and (r["arm"], r["kernel_width"]) != (PRIMARY_ARM, PRIMARY_K)
    }
    for row in rows:
        primary = (row["arm"], row["kernel_width"]) == (PRIMARY_ARM, PRIMARY_K)
        row["n_tests"] = None if primary or not row["_on_budget"] else len(secondary)

    out = results / "stage3"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "core.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["arm"], r["kernel_width"], r["k"], r["seed"])))
    print(f"Wrote {path} ({len(rows)} row(s), {len(families)} family/families)")
    return path
