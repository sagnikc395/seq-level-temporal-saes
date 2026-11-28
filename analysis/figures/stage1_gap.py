"""Stage 1 figure (#13): the control-adjusted gap G with its 95% bootstrap interval, one panel per behavior, against K.

Reads results/stage1/gap.csv (frozen schema, results/SCHEMA.md).  G is already measured against the matched control: gap.py takes
max(single, control) inside every resample, so the control is part of every plotted point and the CSV carries no separate control rows.
The 0.03 pass bar is drawn in every panel.  A behavior with no row at the primary K (gap.PRIMARY_K) is refused: its headline point would be missing.

shortcut: only the layer-8 rows are drawn; upgrade: one panel column per layer once the layer sweep exists.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.make_tables import read_stage_csv
from stsae.measure.gap import PRIMARY_K, VerdictConfig


def panel_data(rows: list[dict[str, str]]) -> dict[str, list[dict[str, float | str]]]:
    """behavior -> points sorted by K (layer 8 only), each with K, G, ci_lo, ci_hi, verdict: exactly the CSV cells, as floats."""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if float(r["layer"]) == 8:
            by[r["behavior"]].append({"K": float(r["K"]), "G": float(r["G"]), "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"]), "verdict": r["verdict"]})
    for b, pts in by.items():
        if PRIMARY_K not in {p["K"] for p in pts}:
            raise SystemExit(f"stage1/gap.csv: behavior {b!r} has no row at the primary K = {PRIMARY_K}; refusing to draw it")
        pts.sort(key=lambda p: p["K"])
    return dict(by)


def draw(data: dict[str, list[dict[str, float | str]]]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bar = VerdictConfig().threshold_g
    fig, axes = plt.subplots(1, len(data), figsize=(4 * len(data), 4), squeeze=False, layout="constrained", sharey=True)
    for ax, (behavior, pts) in zip(axes[0], sorted(data.items())):
        k = [p["K"] for p in pts]
        g = [p["G"] for p in pts]
        ax.errorbar(k, g, yerr=[[p["G"] - p["ci_lo"] for p in pts], [p["ci_hi"] - p["G"] for p in pts]], fmt="o", capsize=4)
        ax.axhline(bar, linestyle="--", color="black", label=f"pass bar {bar:g}")
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set(title=f"{behavior} ({pts[0]['verdict']})", xlabel="window length K", xticks=k)
        ax.legend()
    axes[0][0].set_ylabel("control-adjusted gap G (AUROC)")
    return fig


def render(results: Path, out: Path) -> Path:
    import matplotlib.pyplot as plt

    fig = draw(panel_data(read_stage_csv(results, "stage1/gap.csv")))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "stage1_gap.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    a = ap.parse_args()
    print(render(a.results, a.out))


if __name__ == "__main__":
    main()
