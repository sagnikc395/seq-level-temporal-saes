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
GOLD = "#b8860b"  # third series where the teal above is too close to BLUE
PILOT = ROOT / "results/stage3/pilot_dictionaries.csv"
PROBE = ROOT / "docs/side_experiments/2026-12-13/probe20/probe20.json"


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
    control = axbench_control()
    estimates = [(-original["S_mine"], -hi, -lo),
                 (contrast["point"], contrast["ci_lo"], contrast["ci_hi"]),
                 control]
    # The control has to be the larger effect, or the slide's reading is wrong.
    if control[0] <= contrast["point"]:
        raise ValueError("AxBench control no longer exceeds the fresh contrast")

    fig, ax = plt.subplots(figsize=(4.3, 2.0), layout="constrained")
    ax.axvline(0, color="#767676", linewidth=0.9)
    for y, (point, lo, hi) in enumerate(estimates):
        colour = ORANGE if y == 2 else BLUE
        ax.errorbar(point, y, xerr=[[point - lo], [hi - point]],
                    fmt="o", color=colour, capsize=3)
    ax.set(yticks=[0, 1, 2],
           yticklabels=["Original", "Fresh", "AxBench\ncontrol"], ylim=(2.6, -0.6),
           xlim=(-0.004, 0.068), xticks=[0, 0.02, 0.04, 0.06],
           xlabel="AUROC difference (shared − separate)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "stage1_readers")


def axbench_control():
    """shared - separate on the AxBench control, from the committed #99 table."""
    table = ROOT / "docs/stage1_evidence/issue-99/main_table.csv"
    with table.open(newline="") as source:
        rows = {row["quantity"]: row["axbench_control"] for row in csv.DictReader(source)}
    point = float(rows["shared_minus_separate"])
    lo, hi = (float(bound) for bound in rows["shared_minus_separate_ci"].strip("[]").split(","))
    return point, lo, hi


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


def pilot_rows():
    """Standard Pythia-160M, 50M tokens, revival 1M, causal, natural token order."""
    with PILOT.open(newline="") as source:
        return [row for row in csv.DictReader(source)
                if (row["model"], row["total_tokens"], row["dead_after_tokens"], row["causal"],
                    row["shuffled_tokens"], row["lr"], row["reproduced"])
                == ("standard", "50000000", "1000000", "True", "False", "0.0003", "True")]


def seeds(rows, arm, kernel_width, k):
    """The parameter-matched dictionary only (M x K = 16,384), so larger or smaller ones are not mixed in."""
    group = sorted((row for row in rows
                    if (row["arm"], row["kernel_width"], row["k"], row["n_atoms"])
                    == (arm, str(kernel_width), str(k), str(16384 // kernel_width))),
                   key=lambda row: row["seed"])
    if [row["seed"] for row in group] != ["0", "1", "2"]:
        raise ValueError(f"Expected seeds 0-2 for {arm} K={kernel_width} k={k}")
    return group


def check(values, expected):
    """The means quoted in the results index must be what is plotted."""
    if abs(mean(values) - expected) > 0.0006:
        raise ValueError(f"Mean {mean(values):.4f} is not the reported {expected}")


def pilot_budget():
    rows = pilot_rows()
    reported = {"batchtopk": (0.708, 0.794, 0.852, 0.887), "conv": (0.756, 0.766, 0.801, 0.841)}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True, layout="constrained")
    panels = [("Codes chosen per token", lambda row: float(row["k"]), (5, 10, 20, 40)),
              ("Entries written per token", lambda row: float(row["measured_writes"]), (5, 10, 20, 40, 80, 160))]
    for ax, (title, x_of, ticks) in zip(axes, panels):
        for arm, width, label, color, marker in [("batchtopk", 1, "BatchTopK", BLUE, "o"),
                                                 ("conv", 4, "Conv-SAE, K=4", ORANGE, "s")]:
            xs, ys = [], []
            for k, expected in zip((5, 10, 20, 40), reported[arm]):
                group = seeds(rows, arm, width, k)
                values = [float(row["fve_heldout"]) for row in group]
                check(values, expected)
                x = mean(map(x_of, group))
                xs.append(x)
                ys.append(mean(values))
                ax.scatter([x] * 3, values, color=color, alpha=0.55, marker=marker, s=15, zorder=3)
            ax.plot(xs, ys, color=color, marker=marker, markersize=3, label=label)
        ax.set_xscale("log", base=2)
        ax.set(xticks=ticks, xticklabels=[str(t) for t in ticks], xlabel=title)
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.24)
    axes[0].set_ylabel("Held-out variance explained")
    axes[0].legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, "stage3_budget")


def pilot_width():
    rows = pilot_rows()
    widths = [(1, "batchtopk", 16384, 0.852, BLUE, "o"), (2, "conv", 8192, 0.841, ORANGE, "s"),
              (4, "conv", 4096, 0.801, ORANGE, "s"), (8, "conv", 2048, 0.732, ORANGE, "s")]
    fig, ax = plt.subplots(figsize=(4.3, 2.55), layout="constrained")
    means = []
    for i, (width, arm, n_atoms, expected, color, marker) in enumerate(widths):
        group = seeds(rows, arm, width, 20)
        if {row["n_atoms"] for row in group} != {str(n_atoms)}:
            raise ValueError(f"Unexpected dictionary size at K={width}")
        values = [float(row["fve_heldout"]) for row in group]
        check(values, expected)
        means.append(mean(values))
        ax.scatter([i - 0.05, i, i + 0.05], values, color=color, alpha=0.55, marker=marker, s=15, zorder=3)
        ax.scatter([i], [mean(values)], color=color, marker=marker, s=30, zorder=4)
        ax.annotate(f"{mean(values):.3f}", (i, mean(values)), textcoords="offset points",
                    xytext=(8, 2), fontsize=8, color="#333333")
    ax.plot(range(4), means, color="#767676", linewidth=0.9, zorder=2)
    ax.set(xticks=range(4), xlim=(-0.4, 3.6),
           xticklabels=["K=1 (BatchTopK)\n16,384", "K=2\n8,192", "K=4\n4,096", "K=8\n2,048"],
           xlabel="Kernel width, and number of atoms", ylabel="Held-out variance explained")
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.24)
    save(fig, "stage3_width")


def pilot_probe():
    probes = json.loads(PROBE.read_text())["probes"]
    arms = [("A1", "BatchTopK, one token", BLUE, "o", "none", None),
            ("B4", "BatchTopK, four tokens", BLUE, "o", BLUE, None),
            ("C1", "Conv-SAE K=4", ORANGE, "s", ORANGE, None),
            ("T1", "T-SAE, one token", GOLD, "^", "none", None),
            ("T4", "T-SAE, four tokens", GOLD, "^", GOLD, None)]
    reported = {"A1": 0.631, "B4": 0.663, "C1": 0.630, "T1": 0.633, "T4": 0.670}
    fig, ax = plt.subplots(figsize=(4.9, 2.8), layout="constrained")
    for a, (arm, label, color, marker, face, _) in enumerate(arms):
        for i, k in enumerate((1, 5, 20)):
            values = [probes[f"{arm} k={k} seed={s}"]["test_auroc"] for s in (0, 1, 2)]
            if k == 20:
                check(values, reported[arm])
            x = i + (a - 2) * 0.14
            ax.scatter([x] * 3, values, color=color, alpha=0.35, marker=".", s=18, zorder=2)
            ax.scatter([x], [mean(values)], marker=marker, s=34, facecolors=face, edgecolors=color,
                       linewidths=1.3, zorder=3, label=label if i == 0 else None)
    ax.set(xticks=range(3), xticklabels=["1", "5", "20"], ylim=(0.5, 0.72),
           xlabel="Features given to the probe", ylabel="Test AUROC (chance 0.5)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.24)
    fig.legend(loc="outside upper center", ncols=2, frameon=False, fontsize=8)
    save(fig, "stage3_probe")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    reader_contrast()
    reconstruction()
    pilot_budget()
    pilot_width()
    pilot_probe()
