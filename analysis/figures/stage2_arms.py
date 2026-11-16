"""Plot Stage 2 success against α, with prompting as a fixed reference."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.make_tables import read_stage_csv, require_prompting_arm


def _figure(behavior: str, rows: list[dict[str, str]]):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    groups: dict[tuple[int, int], list[dict[str, str]]] = defaultdict(list)
    prompts: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = int(float(row["K"]))
        if float(row["arm"]) == 8:
            prompts[key].append(row)
        else:
            groups[(int(float(row["arm"])), key)].append(row)

    for (arm, k), points in sorted(groups.items()):
        by_alpha: dict[float, list[float]] = defaultdict(list)
        for row in points:
            by_alpha[float(row["alpha"])].append(float(row["success"]))
        alphas = sorted(by_alpha)
        success = [sum(by_alpha[a]) / len(by_alpha[a]) for a in alphas]
        ax.plot(alphas, success, marker="o", label=f"Arm {arm}, K={k}")

    for k, points in sorted(prompts.items()):
        mean_success = sum(float(row["success"]) for row in points) / len(points)
        ax.axhline(mean_success, linestyle="--", color="black", label=f"Prompting, K={k}")

    ax.set(title=behavior, xlabel="Injection strength α", ylabel="Concept success", ylim=(0, 1))
    ax.grid(True, alpha=0.25)
    ax.legend()
    return fig


def render(results: Path, out: Path) -> list[Path]:
    rows = read_stage_csv(results, "stage2/arms.csv")
    require_prompting_arm(rows)
    by_behavior: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_behavior[row["behavior"]].append(row)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for behavior, behavior_rows in sorted(by_behavior.items()):
        path = out / f"{behavior}.png"
        fig = _figure(behavior, behavior_rows)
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
