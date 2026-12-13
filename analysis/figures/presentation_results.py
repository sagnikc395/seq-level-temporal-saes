"""Regenerate the paper and slide figures with uv run python analysis/figures/presentation_results.py."""

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("assets")
BLUE = "#1f4e79"
ORANGE = "#a33b20"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def reader_contrast():
    archived = ROOT / "docs/stage1_evidence/diagnostics/recompute_output.txt"
    original, = (
        row for row in map(json.loads, archived.read_text().splitlines())
        if row["beh"] == "structural" and row["pipe"] == "B"
    )
    fresh = json.loads((ROOT / "docs/workshop_results/paired.json").read_text())
    contrast = fresh["overall"]["shared_minus_separate"]
    # The archive stores separate minus shared, so negate and reverse the interval.
    lo, hi = original["S_CI_mine"]
    estimates = [(-original["S_mine"], -hi, -lo),
                 (contrast["point"], contrast["ci_lo"], contrast["ci_hi"])]

    fig, ax = plt.subplots(figsize=(4.3, 1.8), layout="constrained")
    ax.axvline(0, color="#767676", linewidth=0.9)
    for y, (point, lo, hi) in enumerate(estimates):
        ax.errorbar(point, y, xerr=[[point - lo], [hi - point]],
                    fmt="o", color=BLUE, capsize=3)
    ax.set(yticks=[0, 1], yticklabels=["Original", "Fresh"], ylim=(1.55, -0.55),
           xlim=(-0.002, 0.032), xticks=[0, 0.01, 0.02, 0.03],
           xlabel="AUROC difference (shared − separate)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "stage1_readers")


def reconstruction():
    with (ROOT / "results/baseline_repro/summary.csv").open(newline="") as source:
        rows = [row for row in csv.DictReader(source)
                if row["model"] == "pythia-160m" and not row["tag"]]
    budgets = ["50M", "150M", "500M"]
    arms = [
        ("batchtopk", "BatchTopK", BLUE, "o", -0.05),
        ("tsae", "T-SAE", "#346b62", "^", 0),
        ("conv4", "Conv-SAE", ORANGE, "s", 0.05),
    ]
    fig, ax = plt.subplots(figsize=(4.3, 2.55), layout="constrained")
    for arm, label, color, marker, offset in arms:
        xs, averages = [], []
        for i, budget in enumerate(budgets):
            group = [row for row in rows if row["arm"] == arm and row["budget"] == budget]
            if len(group) != 3 or {row["seed"] for row in group} != {"0", "1", "2"}:
                raise ValueError(f"Expected all three seeds for {arm} at {budget}")
            values = [float(row["fve"]) for row in group]
            x = i + offset
            xs.append(x)
            averages.append(mean(values))
            ax.scatter([x - 0.012, x, x + 0.012], values, color=color, alpha=0.55,
                       marker=marker, s=15, zorder=3)
        ax.plot(xs, averages, color=color, marker=marker, markersize=3, label=label)
    ax.set(xticks=range(len(budgets)), xticklabels=budgets,
           xlabel="Training tokens", ylabel="Fraction of variance explained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.24)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, "stage3_reconstruction")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    reader_contrast()
    reconstruction()
