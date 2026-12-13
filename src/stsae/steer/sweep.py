"""alpha sweep and the area under each arm's success-coherence curve (PLAN.md 3.2).

The AUC is the trapezoidal integral of judge success over the alpha grid,
divided by the swept alpha range -- mean success across the sweep, on the [0,1]
scale H2's `ΔAUC ≥ 0.05` threshold is registered against (PREREGISTRATION.md 3).
Coherence enters the table as the per-alpha `fluency` column, never as a weight
on the AUC, so the threshold keeps its units.  Every arm is integrated over the
same grid anchored at the clean-generation point alpha=0, which is what the
refusals below enforce: an arm swept over its own grid, or over its own set of
completions, would otherwise produce an AUC that is not comparable with the
others and no column would show it.

Ticket: #21.  See PLAN.md for the definition this implements.
"""

from __future__ import annotations

import numpy as np

from stsae.data.behaviors import filter_spans_in_G
from stsae.measure.run_behavior import get_git_commit

PROMPTING_ARM = 8

COLUMNS = (
    "arm", "behavior", "K", "alpha", "success", "fluency", "auc", "ci_lo", "ci_hi",
    "auc_delta", "delta_ci_lo", "delta_ci_hi", "n_bootstrap", "n_tests",
    "n_candidates", "judge_id", "seed", "git_sha",
)


def success_coherence_auc(alphas, success) -> float:
    """Mean judge success over the alpha sweep, on a [0,1] scale.

    ``alphas`` must hold at least two distinct values: one operating point has
    no curve, and reporting it as an AUC is the failure mode the metric exists
    to prevent.
    """
    alphas = np.asarray(alphas, dtype=float)
    success = np.asarray(success, dtype=float)
    if alphas.shape != success.shape or alphas.ndim != 1:
        raise ValueError("alphas and success must be one-dimensional and the same length")
    if not (np.isfinite(alphas).all() and np.isfinite(success).all()):
        raise ValueError("alphas and success must be finite")
    if len(np.unique(alphas)) < 2:
        raise ValueError("an AUC needs at least two distinct alphas, not one operating point")
    if ((success < 0) | (success > 1)).any():
        raise ValueError("success scores must lie in [0, 1]")
    order = np.argsort(alphas)
    alphas, success = alphas[order], success[order]
    return float(np.trapezoid(success, alphas) / (alphas[-1] - alphas[0]))


def _unit(record: dict) -> tuple:
    """The completion a bootstrap resamples: one prompt of one document."""
    return (record["doc_id"], record.get("prompt_index", 0))


def _scores(records: list[dict], field: str) -> np.ndarray:
    values = np.array([float(record[field]) for record in records], dtype=float)
    if ((values < 0) | (values > 1)).any():
        raise ValueError(f"{field} scores must lie in [0, 1]")
    return values


def _curve(records: list[dict], label: str) -> tuple[list[float], dict[float, list[dict]]]:
    """Group one arm's records by alpha, refusing a grid that cannot be compared."""
    by_alpha: dict[float, list[dict]] = {}
    for record in records:
        by_alpha.setdefault(float(record["alpha"]), []).append(record)
    alphas = sorted(by_alpha)
    if 0.0 not in by_alpha:
        raise ValueError(f"{label}: alpha=0 (the clean-generation point) is missing from the sweep")
    units = {alpha: sorted(_unit(r) for r in rows) for alpha, rows in by_alpha.items()}
    reference = units[alphas[0]]
    for alpha in alphas[1:]:
        if units[alpha] != reference:
            raise ValueError(
                f"{label}: alpha={alpha} was graded on {len(units[alpha])} completions and "
                f"alpha={alphas[0]} on {len(reference)}; every alpha needs the same completions"
            )
    return alphas, by_alpha


def _one(values: list, field: str, label: str):
    distinct = sorted(set(values))
    if len(distinct) != 1:
        raise ValueError(f"{label}: rows disagree on {field}: {distinct}")
    return distinct[0]


def _paired_auc_differences(swept: dict, n_bootstrap: int, generator) -> dict:
    """Bootstrap the paired arm contrast over the registered seed × prompt units."""
    groups = {(key[0], key[2], key[3], key[1]): value for key, value in swept.items()}
    contrasts = {}
    behavior_windows = {(key[0], key[1]) for key in groups}
    for behavior, K in sorted(behavior_windows):
        seeds2 = {seed for b, k, seed, arm in groups if (b, k, arm) == (behavior, K, 2)}
        seeds3 = {seed for b, k, seed, arm in groups if (b, k, arm) == (behavior, K, 3)}
        if not seeds2 or not seeds3:
            continue
        if seeds2 != seeds3:
            raise ValueError(f"{behavior}, K={K}: arms 2 and 3 use different seed sets")
        per_unit = []
        reference_units = None
        for seed in sorted(seeds2):
            alpha2, rows2 = groups[(behavior, K, seed, 2)]
            alpha3, rows3 = groups[(behavior, K, seed, 3)]
            if alpha2 != alpha3:
                raise ValueError(f"{behavior}, K={K}, seed={seed}: arms 2 and 3 use different alpha grids")
            # Pair by document and prompt within each seed, then pool seed × prompt units.
            paired2 = {a: {_unit(r): r for r in rows2[a]} for a in alpha2}
            paired3 = {a: {_unit(r): r for r in rows3[a]} for a in alpha3}
            units2, units3 = sorted(paired2[alpha2[0]]), sorted(paired3[alpha3[0]])
            if units2 != units3:
                raise ValueError(
                    f"{behavior}, K={K}, seed={seed}: arms 2 and 3 scored different prompts"
                )
            if reference_units is not None and units2 != reference_units:
                raise ValueError(f"{behavior}, K={K}: seed runs scored different prompts")
            reference_units = units2
            for unit in units2:
                auc2 = success_coherence_auc(
                    alpha2, [paired2[alpha][unit]["success"] for alpha in alpha2],
                )
                auc3 = success_coherence_auc(
                    alpha3, [paired3[alpha][unit]["success"] for alpha in alpha3],
                )
                per_unit.append(auc3 - auc2)
        values = np.asarray(per_unit)
        draws = generator.integers(len(values), size=(n_bootstrap, len(values)))
        sampled = values[draws].mean(axis=1)
        ci_lo, ci_hi = np.quantile(sampled, [0.025, 0.975])
        contrasts[(behavior, 3, K)] = (float(values.mean()), float(ci_lo), float(ci_hi))
    return contrasts


def sweep_alpha(records, *, n_bootstrap: int = 2000, seed: int = 0, git_sha: str | None = None):
    """Aggregate judge-scored records into ``results/stage2/arms.csv`` rows.

    One row per (behavior, arm, K, seed, alpha).  Every injection arm carries
    the AUC of its own alpha curve with a percentile interval bootstrapped over
    completions, resampled jointly across alpha so the interval reflects the
    curve and not one point.  The prompting arm has no alpha, so it carries
    success and fluency with ``alpha``, ``auc`` and the interval left blank
    (PREREGISTRATION.md 3, #50).  ``n_tests`` is the number of AUC-bearing arms
    in this sweep: the secondary family BH corrects over (PREREGISTRATION.md 7).
    """
    if any(record.get("synthetic", False) for record in records):
        raise ValueError("synthetic behavior records cannot be written to results/stage2/arms.csv")
    # Stage 2 injects at p, so a span inside the burn-in would be graded
    # against positions no Stage 3 model ever fit (#41, PLAN.md 3.3).
    records, _ = filter_spans_in_G(records, "stage2 sweep")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    if git_sha is None:
        git_sha = get_git_commit()

    groups: dict[tuple, list[dict]] = {}
    for record in records:
        key = (record["behavior"], int(record["arm"]), int(record["K"]), int(record["seed"]))
        groups.setdefault(key, []).append(record)

    swept = {
        key: _curve(rows, f"arm {key[1]}, {key[0]}, K={key[2]}, seed={key[3]}")
        for key, rows in groups.items()
        if key[1] != PROMPTING_ARM
    }
    grids: dict[str, tuple[tuple, list[float]]] = {}
    for key in sorted(swept):  # the lowest arm sets the reference, so the error is stable
        alphas = swept[key][0]
        reference_key, reference = grids.setdefault(key[0], (key, alphas))
        if alphas != reference:
            raise ValueError(
                f"arm {key[1]}, {key[0]}, K={key[2]}: alpha grid {alphas} differs from "
                f"arm {reference_key[1]}'s {reference}; arms graded on different grids "
                f"have incomparable AUCs"
            )
    n_tests = len({(key[0], key[1], key[2]) for key in swept})
    generator = np.random.default_rng(seed)
    contrasts = _paired_auc_differences(swept, n_bootstrap, generator)

    rows = []
    for key, members in sorted(groups.items()):
        behavior, arm, K, run_seed = key
        label = f"arm {arm}, {behavior}, K={K}, seed={run_seed}"
        judge_id = _one([r["judge_id"] for r in members], "judge_id", label)
        candidates = _one([r.get("n_candidates", "") for r in members], "n_candidates", label)
        if arm == PROMPTING_ARM:
            rows.append({
                "arm": arm, "behavior": behavior, "K": K, "alpha": "",
                "success": float(np.mean(_scores(members, "success"))),
                "fluency": float(np.mean(_scores(members, "fluency"))),
                "auc": "", "ci_lo": "", "ci_hi": "", "n_bootstrap": "", "n_tests": "",
                "auc_delta": "", "delta_ci_lo": "", "delta_ci_hi": "",
                "n_candidates": candidates, "judge_id": judge_id, "seed": run_seed,
                "git_sha": git_sha,
            })
            continue

        alphas, by_alpha = swept[key]
        paired = {alpha: {_unit(r): r for r in rows_at} for alpha, rows_at in by_alpha.items()}
        units = sorted(paired[alphas[0]])
        per_alpha = np.array(
            [[float(paired[alpha][unit]["success"]) for unit in units] for alpha in alphas]
        )
        auc = success_coherence_auc(alphas, per_alpha.mean(axis=1))
        draws = generator.integers(len(units), size=(n_bootstrap, len(units)))
        resampled = np.array(
            [success_coherence_auc(alphas, per_alpha[:, draw].mean(axis=1)) for draw in draws]
        )
        ci_lo, ci_hi = (float(v) for v in np.quantile(resampled, [0.025, 0.975]))
        delta = contrasts.get((behavior, 3, K), ("", "", "")) if arm == 3 else ("", "", "")
        for alpha in alphas:
            at_alpha = by_alpha[alpha]
            rows.append({
                "arm": arm, "behavior": behavior, "K": K, "alpha": alpha,
                "success": float(np.mean(_scores(at_alpha, "success"))),
                "fluency": float(np.mean(_scores(at_alpha, "fluency"))),
                "auc": auc, "ci_lo": ci_lo, "ci_hi": ci_hi, "n_bootstrap": n_bootstrap,
                "auc_delta": delta[0], "delta_ci_lo": delta[1], "delta_ci_hi": delta[2],
                "n_tests": n_tests, "n_candidates": candidates, "judge_id": judge_id,
                "seed": run_seed, "git_sha": git_sha,
            })
    return [{column: row[column] for column in COLUMNS} for row in rows]
