"""Stage 1 figure (#13): the control-adjusted gap G with its 95% bootstrap interval, one row of panels per behavior and one column per layer (layer 8 first), against K.

Reads results/stage1/gap.csv (frozen schema, results/SCHEMA.md).  G is already measured against the matched control: gap.py takes
max(single, control) inside every resample, so the control is part of every plotted point and the CSV carries no separate control rows.
The 0.03 pass bar is drawn in every panel.  A (behavior, layer) with no row at the primary K (gap.PRIMARY_K) is refused: its headline point would be missing.

Layer 8 carries the K curve (K = 2, 4, 6, 8); layers 4 and 11 have K = 4 only.  Only the K = 4, layer-8 rows carry a verdict; the rest are descriptive.
Layer labels are the CSV's: layer 8 is hidden_states hook 9 (the output of block 8); layers 4 and 11 are hooks 4 and 11 (the outputs of blocks 3 and 10),
so the three layers are not evenly spaced.  For K > 4 the window also sees offsets 4 to 7, which the single baseline (offsets 0 to 3) does not, so G grows with K by construction.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.make_tables import read_stage_csv
from stsae.measure.gap import PRIMARY_K, VerdictConfig


def panel_data(rows: list[dict[str, str]]) -> dict[tuple[str, int], list[dict[str, float | str]]]:
    """(behavior, layer) -> points sorted by K, each with K, G, ci_lo, ci_hi, verdict: exactly the CSV cells, as floats.  Layer 0 is the sanity layer: not drawn."""
    by: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        if float(r["layer"]) != 0:
            by[(r["behavior"], int(float(r["layer"])))].append(
                {"K": float(r["K"]), "G": float(r["G"]), "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"]), "verdict": r["verdict"]})
    for (b, ly), pts in by.items():
        if PRIMARY_K not in {p["K"] for p in pts}:
            raise SystemExit(f"stage1/gap.csv: behavior {b!r} at layer {ly} has no row at the primary K = {PRIMARY_K}; refusing to draw it")
        pts.sort(key=lambda p: p["K"])
    return dict(by)


def draw(data: dict[tuple[str, int], list[dict[str, float | str]]]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bar = VerdictConfig().threshold_g
    behaviors = sorted({b for b, _ in data})
    layers = sorted({ly for _, ly in data}, key=lambda ly: (ly != 8, ly))          # the headline layer first
    fig, axes = plt.subplots(len(behaviors), len(layers), figsize=(3.6 * len(layers), 3.4 * len(behaviors)), squeeze=False, layout="constrained", sharey=True)
    for i, b in enumerate(behaviors):
        for j, ly in enumerate(layers):
            ax = axes[i][j]
            pts = data.get((b, ly))
            if pts is None:
                ax.set_axis_off()
                continue
            for gated, label in ((True, "carries a verdict (K = 4, layer 8)"), (False, "descriptive, no verdict")):
                sub = [p for p in pts if bool(p["verdict"]) == gated]
                if sub:
                    ax.errorbar([p["K"] for p in sub], [p["G"] for p in sub], yerr=[[p["G"] - p["ci_lo"] for p in sub], [p["ci_hi"] - p["G"] for p in sub]],
                                fmt="o", capsize=4, color="C0", mfc="C0" if gated else "white", label=label)
                    if gated:
                        for p in sub:
                            ax.annotate(str(p["verdict"]), (p["K"], p["G"]), textcoords="offset points", xytext=(8, 6), fontsize=8)
            ax.axhline(bar, linestyle="--", color="black", label=f"pass bar {bar:g}")
            ax.axhline(0, color="grey", linewidth=0.8)
            ax.set(title=f"{b}, layer {ly}", xlabel="window length K", xticks=[p["K"] for p in pts])
            if i == 0 and j == 0:
                ax.legend()
        axes[i][0].set_ylabel("control-adjusted gap G (AUROC)")
    fig.supxlabel("layer 8 = hidden_states hook 9; layers 4 and 11 = hooks 4 and 11.  For K > 4 the window sees offsets 4 to 7 that the single baseline does not.", fontsize=8)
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
