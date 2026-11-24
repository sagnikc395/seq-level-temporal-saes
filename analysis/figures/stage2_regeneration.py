"""Plot H3 regeneration alignment with its random-direction null band."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.make_tables import read_stage_csv


def render(results: Path, out: Path) -> list[Path]:
    rows = read_stage_csv(results, "stage2/regeneration.csv")
    by_behavior: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_behavior[row["behavior"]].append(row)

    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for behavior, behavior_rows in sorted(by_behavior.items()):
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        by_seed: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in behavior_rows:
            by_seed[row["seed"]].append(row)

        for seed, seed_rows in sorted(by_seed.items()):
            seed_rows.sort(key=lambda row: float(row["tau"]))
            tau = [float(row["tau"]) for row in seed_rows]
            profile = [float(row["R_tau"]) for row in seed_rows]
            lower = [profile[i] - float(row["ci_lo"]) for i, row in enumerate(seed_rows)]
            upper = [float(row["ci_hi"]) - profile[i] for i, row in enumerate(seed_rows)]
            null_lo = [float(row["null_lo"]) for row in seed_rows]
            null_hi = [float(row["null_hi"]) for row in seed_rows]
            ax.fill_between(
                tau, null_lo, null_hi, alpha=0.2, color="gray", label="Random-direction null"
            )
            ax.errorbar(
                tau,
                profile,
                yerr=[lower, upper],
                marker="o",
                capsize=3,
                label=f"Rτ, seed {seed}",
            )

        ax.axhline(0, color="black", linewidth=0.8)
        ax.set(title=behavior, xlabel="Lag τ", ylabel="Rτ", ylim=(-1, 1))
        ax.set_xticks(sorted({float(row["tau"]) for row in behavior_rows}))
        ax.grid(True, alpha=0.25)
        ax.legend()
        path = out / f"{behavior}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = render(args.results, args.out)
    print(f"wrote {', '.join(map(str, paths))}")


if __name__ == "__main__":
    main()
