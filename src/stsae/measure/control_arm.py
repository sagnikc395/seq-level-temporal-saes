"""Score the AxBench control with gap.py's own bootstrap and read it against the pre-registered rule (#10).

``python -m stsae.measure.control_arm --run-id s1-axbench-v3_20261130 --runs-dir runs --out-run-id s1-axbench-gap-v3_20261130``

The rule is the PREREGISTRATION.md section 10 rows of 2026-11-30: the control is *clean* if the upper 97.5% bound of G is below
``DEFAULT_THRESHOLD_G``; *contaminated* if G >= that and the lower bound is above 0; *uninformative* if ``select_best_single`` is at or above
the ceiling or below the floor; otherwise *inconclusive*.  It is read-only: nothing here enters the H1 verdict or the Holm family.

No metric is reimplemented.  ``gap.bootstrap_gap_single_behavior`` is called as is, with layer 8 as its "L8" sweep.  It branches on the
behavior name only for ``"entities"`` (G = D_L8 - D_L0); any other name silently takes D_L0 := 0.  AxBench positives and donors are different
texts, so the window tokens are not identical across the classes and the structural precondition for D_L0 := 0 fails: the governing rule is the
entities one, and ``D_L8`` alone is reported beside it as descriptive.

shortcut: the same call as ``gap_layers.layer_gap`` on PR #93, kept here so this PR does not depend on that one; collapse to it once #93 merges.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from stsae.measure.gap import (
    CONFIRMATORY_TAU_MAX,
    DEFAULT_CEILING_THRESHOLD,
    DEFAULT_FLOOR_THRESHOLD,
    DEFAULT_THRESHOLD_G,
    bootstrap_gap_single_behavior,
)

GOVERNING_RULE = "entities"          # gap.py's name for G = D_L8 - D_L0 (see the module docstring)


def gap_from_metadata(meta: dict, rule: str, B: int, seed: int, behavior: str | None = None) -> dict[str, Any]:
    """One run's ``test_metadata.json`` -> gap.py's result dict.  ``rule`` is the behavior name gap.py sees ("entities" or "structural")."""
    for key in ("scores", "tau_star", "confirmatory", "probe_type", "converged", "c_at_edge", "select_aurocs"):
        for ly in ("L8", "L0"):
            if ly not in meta.get(key, {}):
                raise ValueError(f"test_metadata has no {key!r} for layer {ly!r}")
    for ly in ("L8", "L0"):                                                     # the same guard analyze_gap applies to the selected single probe
        name = f"single_tau_{int(meta['tau_star'][ly])}"
        if meta["confirmatory"][ly].get(name) is not True or meta["probe_type"][ly].get(name) != "single":
            raise ValueError(f"{name} in {ly} must be a confirmatory single-position probe")
    sel = meta["select_aurocs"]["L8"]
    best_single = max(float(sel[f"single_tau_{t}"]) for t in range(CONFIRMATORY_TAU_MAX + 1))
    pick = lambda key: {"L8": meta[key]["L8"], "L0": meta[key]["L0"]}           # noqa: E731
    res = bootstrap_gap_single_behavior(
        y=np.asarray(meta["y"], dtype=np.int64), clusters=np.asarray(meta["cluster"], dtype=object),
        scores_L8=meta["scores"]["L8"], scores_L0=meta["scores"]["L0"],
        tau_star_L8=int(meta["tau_star"]["L8"]), tau_star_L0=int(meta["tau_star"]["L0"]),
        behavior=rule, B=B, seed=seed, select_best_single=best_single,
        confirmatory_flags=pick("confirmatory"), probe_types=pick("probe_type"),
        converged_flags=pick("converged"), c_at_edge_flags=pick("c_at_edge"),
    )
    res["behavior"] = behavior or rule
    return res


def read_control(res: dict[str, Any]) -> str:
    """'uninformative' | 'clean' | 'contaminated' | 'inconclusive', in that order of precedence."""
    best = float(res["select_best_single"])
    if best >= DEFAULT_CEILING_THRESHOLD or best < DEFAULT_FLOOR_THRESHOLD:
        return "uninformative"
    g = res["primary_gap_G"]
    if g["ci_97_5"] < DEFAULT_THRESHOLD_G:
        return "clean"
    if g["point_estimate"] >= DEFAULT_THRESHOLD_G and g["ci_2_5"] > 0:
        return "contaminated"
    return "inconclusive"


def check_against(res: dict[str, Any], committed: dict[str, Any]) -> list[str]:
    """Fields of ``res`` that differ from a committed gap entry (empty list = exact reproduction)."""
    bad = []
    for key in ("primary_gap_G", "D_L8", "select_best_single", "tau_star_L8"):
        got, want = res[key], committed[key]
        if isinstance(got, dict):                       # holm_p is set later, across the family, by analyze_gap; the bootstrap leaves it None
            got, want = {k: v for k, v in got.items() if k != "holm_p"}, {k: v for k, v in want.items() if k != "holm_p"}
        if got != want:
            bad.append(f"{key}: {got!r} != {want!r}")
    return bad


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--rule", default=GOVERNING_RULE, choices=("entities", "structural"))
    ap.add_argument("--check-against", help="committed gap json; reproduce its entry for --check-behavior instead of scoring AxBench")
    ap.add_argument("--check-behavior", choices=("structural", "entities"))
    ap.add_argument("--out-run-id")
    args = ap.parse_args(argv)

    meta = json.loads((Path(args.runs_dir) / args.run_id / "test_metadata.json").read_text())
    if args.check_against:
        committed = json.loads(Path(args.check_against).read_text())["behaviors"][args.check_behavior]
        res = gap_from_metadata(meta, args.rule, args.B, args.seed, behavior=args.check_behavior)
        bad = check_against(res, committed)
        print(f"reproduce {args.check_behavior} (rule {args.rule}): " + ("EXACT" if not bad else "MISMATCH " + "; ".join(bad)))
        raise SystemExit(1 if bad else 0)

    if args.rule != GOVERNING_RULE:
        raise SystemExit(f"the pre-registered rule for the control is {GOVERNING_RULE!r}")
    res = gap_from_metadata(meta, GOVERNING_RULE, args.B, args.seed, behavior="axbench")
    out = {"reading": read_control(res), "rule_for_layer0": GOVERNING_RULE, "B": args.B, "seed": args.seed, "result": res,
           "D_L8_descriptive": res["D_L8"]}
    print(json.dumps({k: out[k] for k in ("reading", "rule_for_layer0")}), "G", res["primary_gap_G"], "D_L8", res["D_L8"],
          "select_best_single", res["select_best_single"])
    if args.out_run_id:
        d = Path(args.runs_dir) / args.out_run_id
        d.mkdir(parents=True, exist_ok=False)
        (d / "axbench_control.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
