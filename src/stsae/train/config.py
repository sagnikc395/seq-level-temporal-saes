"""Config loading: one base YAML, a grid file for SLURM arrays, CLI overrides."""

from __future__ import annotations

import copy
import itertools
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _coerce(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def set_path(cfg: dict, dotted: str, value: Any) -> None:
    """In-place ``cfg['a']['b'] = value`` for a dotted key."""
    node = cfg
    parts = dotted.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """``--set model.k=5 train.total_tokens=1_000_000``."""
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, _, value = item.partition("=")
        set_path(cfg, key, _coerce(value))
    return cfg


def expand_grid(grid: dict) -> list[dict]:
    """Expand ``sweep`` (cartesian product) + ``runs`` (explicit rows) into a
    flat, index-stable list of override dicts.  The index is the SLURM array id,
    so **never reorder this file mid-sprint** -- append only.
    """
    rows: list[dict] = []
    for block in grid.get("blocks", []):
        base = block.get("base", {})
        sweep = block.get("sweep", {})
        keys = list(sweep)
        combos = list(itertools.product(*(sweep[k] for k in keys))) if keys else [()]
        for combo in combos:
            row = copy.deepcopy(base)
            for k, v in zip(keys, combo):
                set_path(row, k, copy.deepcopy(v))
            if block.get("name"):
                row.setdefault("_block", block["name"])
            rows.append(row)
    rows.extend(grid.get("runs", []))
    return rows


def load_config(
    config: str | Path,
    grid: str | Path | None = None,
    index: int | None = None,
    overrides: list[str] | None = None,
) -> dict:
    cfg = yaml.safe_load(Path(config).read_text())
    if grid is not None:
        rows = expand_grid(yaml.safe_load(Path(grid).read_text()))
        if index is None or not (0 <= index < len(rows)):
            raise IndexError(f"grid index {index} out of range (0..{len(rows) - 1})")
        cfg = _deep_merge(cfg, rows[index])
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return resolve_derived(cfg)


def resolve_derived(cfg: dict) -> dict:
    """Fill in the accounting rules from PLAN.md 1.1 / 1.2 so configs stay short.

    ``model.n_atoms: param_matched``  -> ``budget_atoms // K``
    ``model.k: matched``              -> ``effective_l0_target // K``
    """
    cfg = copy.deepcopy(cfg)
    m = cfg.setdefault("model", {})
    kw = int(m.get("kernel_width", 1))
    acct = cfg.get("accounting", {})
    if m.get("n_atoms") == "param_matched":
        m["n_atoms"] = int(acct.get("budget_atoms", 16384)) // kw
    if m.get("n_atoms") == "feature_matched":
        m["n_atoms"] = int(acct.get("budget_atoms", 16384))
    if m.get("k") == "matched":
        m["k"] = max(1, round(int(acct.get("effective_l0_target", 20)) / kw))
    return cfg


def run_id(cfg: dict) -> str:
    m = cfg["model"]
    parts = [cfg.get("arm", m.get("arm", "conv")), f"K{m.get('kernel_width', 1)}",
             f"M{m['n_atoms']}", f"k{m['k']}", f"s{cfg.get('seed', 0)}"]
    if not m.get("causal", True):
        parts.insert(1, "noncausal")
    if cfg.get("tag"):
        parts.append(str(cfg["tag"]))
    return "-".join(parts)
