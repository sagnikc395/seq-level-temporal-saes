"""Epiplexity heuristic: area under the training-loss curve above its final loss, natural vs shuffled token order.  Stage 3's go/no-go.

Ticket: #16.  Definitions are PREREGISTRATION.md section 6 plus the amendment text (docs/epiplexity_amendment_draft.md):
the area integrates the mse term only (AuxK excluded), by the trapezoid rule over tokens seen, from the first logged step; the final
loss ``L_f`` is the mean mse over the last 1% of steps; resumed runs and pairs that differ in steps, tokens or lr are refused; the 95%
interval is a t-interval over the per-pair rho values.

Input is the stdout of ``python -m stsae.train`` with ``train.log_every=1`` (one JSON line per step).
shortcut: the area is signed (a curve that dips under its own L_f counts negative); clip at 0 if the spec is read as "positive part".
shortcut: t-quantiles are tabulated for 1..10 degrees of freedom (at most 11 seed pairs); extend the table if n grows.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
GO_RHO, NO_GO_UPPER = 0.10, 0.05
S2_MIN = 0.05            # calibration: a planted gap this large in the final loss must be visible in rho


def read_header(text: str) -> dict:
    """The ``node=... cond=... order=... seed=... perm_seed=... kw=... tokens=...`` line the sbatch echoes; it is the record of what a log is."""
    line = next((l for l in text.splitlines() if l.startswith("node=")), None)
    if line is None:
        raise ValueError("no header line (was this run launched by epiplexity_train.sbatch?)")
    h = dict(re.findall(r"(\w+)=(\S+)", line))
    for k in ("cond", "order", "seed", "perm_seed", "kw", "tokens"):
        if k not in h:
            raise ValueError(f"header lacks {k}: {line}")
    return h


def read_log(path: str | Path) -> dict:
    """Parse one run's stdout. Refuses resumed runs and logs that are not one line per step (``log_every=1``)."""
    text = Path(path).read_text()
    if "resumed from" in text:
        raise ValueError(f"{path}: a resumed run replays its data; refused")
    rows = [json.loads(line) for line in text.splitlines() if line.startswith('{"step"')]
    if not rows:
        raise ValueError(f"{path}: no step lines")
    steps = np.array([r["step"] for r in rows])
    if not np.array_equal(steps, np.arange(1, len(rows) + 1)):
        raise ValueError(f"{path}: steps are not 1..N consecutive (was train.log_every=1?)")
    return {"header": read_header(text), "steps": steps, "tokens": np.array([r["tokens"] for r in rows], float), "lr": np.array([r["lr"] for r in rows], float),
            "mse": np.array([r["mse"] for r in rows], float),
            "warmup_end": int(np.argmax([r["lr"] for r in rows]))}       # 0-based index of the first step at peak lr: where warmup ends


def final_loss(mse: np.ndarray) -> float:
    return float(mse[-max(1, math.ceil(0.01 * len(mse))):].mean())


def loss_curve_area(tokens: np.ndarray, mse: np.ndarray, start: int = 0) -> tuple[float, float]:
    """(A, L_f): trapezoid area of ``mse - L_f`` over tokens seen from index ``start``; L_f is the mean of the last 1% of steps."""
    lf = final_loss(mse)
    return float(np.trapezoid(mse[start:] - lf, tokens[start:])), lf


def _same_budget(a: dict, b: dict) -> None:
    if len(a["steps"]) != len(b["steps"]):
        raise ValueError(f"step counts differ: {len(a['steps'])} vs {len(b['steps'])}")
    if not np.array_equal(a["tokens"], b["tokens"]):
        raise ValueError("token counts differ between the two runs")
    if not np.array_equal(a["lr"], b["lr"]):
        raise ValueError("lr schedules differ between the two runs")


def check_pair(a: dict, b: dict, kind: str) -> None:
    """Pair runs by their headers, never by file name or job id. kind: order (a natural, b shuffled, same seed and perm seed),
    perm (both shuffled, same seed, perm seed differs: C3a), seed (both natural, seed differs: C3b). Always: same cond, kw and tokens."""
    ha, hb = a["header"], b["header"]
    same = ["cond", "kw", "tokens"] + {"order": ["seed", "perm_seed"], "perm": ["seed"], "seed": []}[kind]
    diff = {"order": ["order"], "perm": ["perm_seed"], "seed": ["seed"]}[kind]
    want = {"order": ("natural", "shuffled"), "perm": ("shuffled", "shuffled"), "seed": ("natural", "natural")}[kind]
    bad = [k for k in same if ha[k] != hb[k]] + [k for k in diff if ha[k] == hb[k]]
    if bad or (ha["order"], hb["order"]) != want:
        raise ValueError(f"not a {kind!r} pair: {ha} vs {hb} (offending: {bad})")


def pair_stats(nat: dict, shuf: dict) -> dict:
    """One seed pair: area_natural, area_shuffled, delta_e, rho, plus S1 (rho_post_warmup) and S2 (final_gap)."""
    _same_budget(nat, shuf)
    w = nat["warmup_end"]
    an, lfn = loss_curve_area(nat["tokens"], nat["mse"])
    as_, lfs = loss_curve_area(shuf["tokens"], shuf["mse"])
    an1, _ = loss_curve_area(nat["tokens"], nat["mse"], start=w)     # same L_f, area restarted at the end of warmup
    as1, _ = loss_curve_area(shuf["tokens"], shuf["mse"], start=w)
    return {"area_natural": an, "area_shuffled": as_, "delta_e": an - as_, "rho": (an - as_) / as_,
            "rho_post_warmup": (an1 - as1) / as1, "final_gap": 1 - lfn / lfs}


def t_interval(x: list[float]) -> tuple[float, float, float]:
    """(mean, lo, hi), 95% t-interval over the per-pair values."""
    n = len(x)
    if n < 2 or n - 1 not in T975:
        raise ValueError(f"t-interval needs 2..11 pairs, got {n}")
    m, se = float(np.mean(x)), float(np.std(x, ddof=1) / math.sqrt(n))
    return m, m - T975[n - 1] * se, m + T975[n - 1] * se


def decide(rho: float, lo: float, hi: float) -> str:
    """PREREGISTRATION.md section 6 table."""
    if rho >= GO_RHO and lo > 0:
        return "go"
    if hi < NO_GO_UPPER:
        return "no-go"
    return "borderline"


def order_comparison(pairs: list[tuple[str, str]], kind: str = "order") -> list[dict]:
    """``pairs`` = [(first_log, second_log)] -> one row per pair (``seed`` read from the header), with the across-pair interval and decision on each."""
    rows = []
    for fa, fb in pairs:
        a, b = read_log(fa), read_log(fb)
        check_pair(a, b, kind)
        rows.append({**pair_stats(a, b), "seed": int(a["header"]["seed"])})
    m, lo, hi = t_interval([r["rho"] for r in rows])
    d = decide(m, lo, hi)
    return [{**r, "ci_lo": lo, "ci_hi": hi, "decision": d} for r in rows]


def calibration_verdict(by_lambda: dict[float, list[dict]]) -> dict:
    """The insensitivity rule (amendment): ``by_lambda`` maps lambda -> its pair_stats rows (3 seeds). Means over seeds per lambda.

    shortcut: with several qualifying lambdas, "uninformative" is called if S1 < 0.10 at ANY of them; the text says "that lambda" and does not say which.
    """
    per = {lam: {k: float(np.mean([r[k] for r in rs])) for k in ("rho", "rho_post_warmup", "final_gap")} for lam, rs in by_lambda.items()}
    qual = [lam for lam, v in per.items() if v["final_gap"] >= S2_MIN and v["rho"] < GO_RHO]
    if qual:
        verdict = "uninformative" if any(per[lam]["rho_post_warmup"] < GO_RHO for lam in qual) else "insensitive: S1 decides"
    elif any(v["final_gap"] >= S2_MIN for v in per.values()):
        verdict = "sensitive: frozen rho decides"
    else:
        verdict = "inconclusive: frozen rho decides"
    return {"verdict": verdict, "qualifying_lambdas": qual, "per_lambda": per}
