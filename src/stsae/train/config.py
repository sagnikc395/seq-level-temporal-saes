"""Config loading: one base YAML, a grid file for SLURM arrays, CLI overrides."""

from __future__ import annotations

import copy
import itertools
from pathlib import Path
from typing import Any

import yaml

from ..config import PINNABLE_FIELDS


def merge_config(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_config(out[k], v)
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
        for combo in itertools.product(*sweep.values()):
            row = copy.deepcopy(base)
            for k, v in zip(keys, combo):
                set_path(row, k, copy.deepcopy(v))
            if block.get("name"):
                row.setdefault("_block", block["name"])
            rows.append(row)
    rows.extend(grid.get("runs", []))
    return rows


def _load_yaml(path: Path, _seen: frozenset[Path] = frozenset()) -> dict:
    """One config file, with an optional ``extends: <other.yaml>`` overlay.

    A second-model config (``configs/gemma.yaml``, #34) differs from the base in
    four fields; copying the other forty would let the two drift apart silently,
    which is exactly the failure the accounting rules exist to prevent.
    """
    cfg = yaml.safe_load(path.read_text())
    parent = cfg.pop("extends", None)
    if parent is None:
        return cfg
    base_path = (path.parent / parent).resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"{path}: extends {parent!r}, which is not a file ({base_path})")
    if base_path in _seen | {path.resolve()}:
        raise ValueError(f"{path}: extends {parent!r}, which is already in the chain")
    return merge_config(_load_yaml(base_path, _seen | {path.resolve()}), cfg)


def load_config(
    config: str | Path,
    grid: str | Path | None = None,
    index: int | None = None,
    overrides: list[str] | None = None,
) -> dict:
    cfg = _load_yaml(Path(config))
    if grid is not None:
        rows = expand_grid(yaml.safe_load(Path(grid).read_text()))
        if index is None or not (0 <= index < len(rows)):
            raise IndexError(f"grid index {index} out of range (0..{len(rows) - 1})")
        cfg = merge_config(cfg, rows[index])
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return resolve_derived(cfg)


def resolve_derived(cfg: dict) -> dict:
    """Fill in the accounting rules from PLAN.md 1.1 / 1.2 / 3.3 so a grid row
    only has to name ``K``.

    ``model.n_atoms: param_matched``   -> ``budget_atoms // K``
    ``model.n_atoms: feature_matched`` -> ``budget_atoms``
    ``model.k: matched``               -> ``effective_l0_target / K`` (fractional)

    It also copies ``accounting.k_max`` onto the model, so every arm masks its
    loss and its metrics to the same ``G`` without a second copy of the rule
    (PLAN.md 3.3).

    An unrecognised sentinel raises instead of being passed through to the
    model, where a string ``n_atoms`` is either a crash far from its cause or,
    worse, a silently wrong dictionary size.
    """
    cfg = copy.deepcopy(cfg)
    m = cfg.setdefault("model", {})
    kw = int(m.get("kernel_width", 1))
    acct = cfg.get("accounting", {})
    budget = int(acct.get("budget_atoms", 16384))

    k_max = int(acct.get("k_max", 8))
    burn_in = int(acct.get("burn_in", 2 * k_max - 2))
    if burn_in != 2 * k_max - 2:
        raise ValueError(
            f"accounting.burn_in={burn_in} contradicts k_max={k_max}: B = 2*k_max - 2 "
            f"= {2 * k_max - 2}. G must be the same position set for every K (PLAN.md 3.3)."
        )
    if kw > k_max:
        raise ValueError(f"model.kernel_width={kw} exceeds accounting.k_max={k_max}")
    m["k_max"] = k_max

    n_atoms = m.get("n_atoms")
    if isinstance(n_atoms, str):
        if n_atoms == "param_matched":
            m["n_atoms"] = budget // kw
        elif n_atoms == "feature_matched":
            m["n_atoms"] = budget
        else:
            raise ValueError(
                f"unknown model.n_atoms sentinel {n_atoms!r}; "
                "expected an int, 'param_matched' or 'feature_matched'"
            )
    # x_s = c * h_{s+1} (#25): both settings are resolved here so they are in
    # config.yaml and metrics.json for every run, and so a typo is a config
    # error rather than a loader that quietly trains on different x.
    d = cfg.setdefault("data", {})
    d.setdefault("drop_sink", True)
    d.setdefault("scale_c", None)
    if not isinstance(d["drop_sink"], bool):
        raise ValueError(f"data.drop_sink must be true or false, got {d['drop_sink']!r}")
    if d["scale_c"] is not None and not (isinstance(d["scale_c"], (int, float))
                                        and not isinstance(d["scale_c"], bool)
                                        and d["scale_c"] > 0):
        raise ValueError(
            f"data.scale_c must be null (take the one measured at cache time) or a "
            f"positive number, got {d['scale_c']!r}"
        )

    # data.expect_d_model (#34): the dimension this config's model is supposed
    # to have, asserted against the activation source in build_loader. Validated
    # here so a typo is a config error, not an assertion that never fires.
    expect_d = d.setdefault("expect_d_model", None)
    if expect_d is not None and not (isinstance(expect_d, int) and not isinstance(expect_d, bool)
                                     and expect_d > 0):
        raise ValueError(
            f"data.expect_d_model must be null or a positive int, got {expect_d!r} (#34)"
        )

    # Provenance pin (#45): validated here, where a typo is a config error rather
    # than a key the loader silently never compares.
    pin = d.setdefault("pin", {})
    if not isinstance(pin, dict):
        raise ValueError(f"data.pin must be a mapping of {list(PINNABLE_FIELDS)}, got {pin!r}")
    unknown = sorted(set(pin) - set(PINNABLE_FIELDS))
    if unknown:
        raise ValueError(
            f"unknown data.pin field(s) {unknown}; expected any of {list(PINNABLE_FIELDS)} (#45)"
        )
    for key in PINNABLE_FIELDS:
        pin.setdefault(key, None)

    k = m.get("k")
    if isinstance(k, str):
        if k == "matched":
            # Exactly 20/K, not round(20/K): rounding costs K=8 a fifth of its
            # write budget, which the +/-10% check then (correctly) rejects.
            # BatchTopK pools over the batch, so a fractional k is meaningful.
            exact = int(acct.get("effective_l0_target", 20)) / kw
            m["k"] = int(exact) if exact.is_integer() else round(exact, 4)
        else:
            raise ValueError(f"unknown model.k sentinel {k!r}; expected an int or 'matched'")
    return cfg


def run_id(cfg: dict) -> str:
    m = cfg["model"]
    parts = [cfg.get("arm", m.get("arm", "conv")), f"K{m.get('kernel_width', 1)}",
             f"M{m['n_atoms']}", f"k{m['k']:g}", f"s{cfg.get('seed', 0)}"]
    if not m.get("causal", True):
        parts.insert(1, "noncausal")
    if cfg.get("tag"):
        parts.append(str(cfg["tag"]))
    return "-".join(parts)
