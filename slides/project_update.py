"""Build the 16:9 project-update PDF with `uv run python slides/project_update.py`."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
GITHUB = "https://github.com/sagnikc395/seq-level-temporal-saes"
MAIN = "d4e1b42b5dc34bb1355af4df8c39a51de7079066"
REPLICATION = "105144549f6d8b290cf062722733dadb8e147004"

INK = "#142A36"
MUTED = "#49616C"
PAPER = "#F9F7F1"
LINE = "#CED8D8"
TEAL = "#006A62"
PALE = "#E2F0EA"
OCHRE = "#8C4A24"
SAND = "#F2E9D9"
WHITE = "#FFFFFF"

# Held-out estimates from docs/workshop_results/paired.json at REPLICATION.
FRESH_AUROC = [
    ("Single", .765068, .7455225, .7856364),
    ("Separate", .807092, .7876918, .8273202),
    ("Shared", .824756, .8057959, .8441963),
]
SHARED_MINUS_SEPARATE = (.017664, .0084438, .0270445)


def evidence(label, path, ref=MAIN):
    return label, f"{GITHUB}/blob/{ref}/{path}"


def issue(number):
    return f"#{number}", f"{GITHUB}/issues/{number}"


def pr(number):
    return f"PR #{number}", f"{GITHUB}/pull/{number}"


def text(ax, x, y, value, size=19, *, color=INK, bold=False, **style):
    return ax.text(x, y, value, fontsize=size, color=color,
                   fontweight="bold" if bold else "normal", va="top",
                   linespacing=1.23, **style)


def box(ax, x, y, width, height, color=PALE):
    ax.add_patch(Rectangle((x, y), width, height, color=color, linewidth=0))


def arrow(ax, x1, y1, x2, y2, color=TEAL):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, color=color, linewidth=1.5))


def frame(number, section, title, *sources, dark=False):
    bg = INK if dark else PAPER
    fg = WHITE if dark else INK
    line = "#58717B" if dark else LINE
    accent = "#A9E1D0" if dark else TEAL
    fig = plt.figure(figsize=(13.3333, 7.5), facecolor=bg)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 100), ylim=(0, 100))
    ax.set_axis_off()
    text(ax, 6, 94, section.upper(), 12, color=accent, bold=True)
    text(ax, 6, 87, title, 32 if not dark else 39, color=fg, bold=True)
    ax.hlines(8, 6, 94, color=line, linewidth=0.9)
    for pos, (label, url) in zip((6, 26, 46, 66), sources):
        text(ax, pos, 5.9, label, 9.5, color=accent, url=url)
    text(ax, 94, 5.9, f"{number:02d}", 9.5, color=accent, ha="right")
    return fig, ax


def point(ax, x, y, heading, body, *, heading_color=TEAL):
    text(ax, x, y, heading, 17, color=heading_color, bold=True)
    text(ax, x, y - 7, body, 17)


def chart(fig, bounds, rows, limits, ticks, xlabel, *, threshold=None):
    ax = fig.add_axes(bounds, facecolor=PAPER)
    for label, spine in ax.spines.items():
        spine.set_visible(label == "bottom")
        spine.set_color(LINE)
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_yticks(range(len(rows)), [row[0] for row in rows])
    ax.tick_params(axis="both", labelsize=14, colors=MUTED, length=0, pad=8)
    ax.grid(axis="x", color=LINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=13, color=MUTED, labelpad=10)
    if threshold is not None:
        ax.axvline(threshold, color=OCHRE, linestyle="--", linewidth=1.5)
    for y, (_, center, lo, hi) in enumerate(rows):
        if lo is not None:
            ax.errorbar(center, y, xerr=[[center - lo], [hi - center]],
                        fmt="o", color=TEAL, markersize=8, linewidth=2, capsize=4)
        else:
            ax.plot(center, y, "o", color=TEAL, markersize=8)
    return ax


def build(pdf, epiplexity):
    fig, ax = frame(1, "PROJECT UPDATE  /  1 DEC 2026",
                    "Sequence-level\ntemporal sparse autoencoders",
                    evidence("Project plan", "PLAN.md"), evidence("Submission plan", "PENDING.md"),
                    dark=True)
    text(ax, 6, 59, "What can several consecutive hidden states tell us,\nand when do their directions need to change over time?",
         23, color="#D9E9E9")
    text(ax, 6, 43, "Sagnik Chatterjee  ·  Deepesh Parpani  ·  Harish Srinivasan", 13, color="#A9E1D0")
    for x, title, body in [
        (6, "MEASURE", "Four-token probes and\nheld-out replication"),
        (36, "INTERVENE", "Matched-strength steering\nand causal controls"),
        (66, "DISCOVER", "Causal convolutional\nsparse dictionaries"),
    ]:
        box(ax, x, 18, 28, 18, "#203F49")
        text(ax, x + 1.5, 33, title, 13, color="#A9E1D0", bold=True)
        text(ax, x + 1.5, 27, body, 16, color=WHITE)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(2, "Research question", "Does added context reveal an ordered sequence?",
                    evidence("Project plan", "PLAN.md"),
                    evidence("Analysis freeze", "docs/workshop_analysis_freeze.md", REPLICATION))
    text(ax, 6, 73, "Illustrative open/closed pair", 15, color=TEAL, bold=True)
    box(ax, 6, 47, 88, 22)
    for x, title in [(8, "State"), (24, "Earlier context and possible closer"), (68, "Same recent words")]:
        text(ax, x, 66, title, 12, color=MUTED, bold=True)
    text(ax, 8, 60, "Open\nClosed", 17, bold=True)
    text(ax, 24, 60, "“The manual … [no closer]\n“The manual … [closer]”", 17)
    text(ax, 68, 60, "… can be read today\n… can be read today", 17)
    point(ax, 6, 40, "Repeated evidence", "A shared direction can average\na persistent open/closed signal.")
    point(ax, 52, 40, "Ordered change", "Different directions at fixed lags\nmay identify a temporal motif.")
    text(ax, 6, 17, "A probe measures what its reader can decode from activations. A causal claim takes an intervention.",
         14, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(3, "The four hypotheses", "Each hypothesis has its own test",
                    evidence("Decision rules", "PREREGISTRATION.md"), evidence("Project plan", "PLAN.md"))
    headings = ("Question", "Registered evidence for support", "Status")
    for x, label in zip((7, 37, 79), headings):
        text(ax, x, 74, label, 13, color=TEAL, bold=True)
    rows = [
        ("H1  Window information", "Control-adjusted AUROC gap ≥ .03 at K=4\nand Holm p < .05.", "Inconclusive"),
        ("H2  Direction by position", "Ordered minus repeated steering AUC ≥ .05\nwith a 95% CI above zero.", "Unmeasured"),
        ("H3  First-slice spread", "Mean later cosine ≥ .20 and CI above\nthe shuffled-direction null.", "Unmeasured"),
        ("H4  Learned motifs", "Learned/supervised AUC ratio ≥ .50 with CI\nabove .50, and learned beats token-local.", "Unmeasured"),
    ]
    for y, (question, criterion, status) in zip((69, 55, 41, 27), rows):
        box(ax, 6, y - 11, 88, 12, PALE if y == 69 else SAND if y in (55, 27) else PAPER)
        text(ax, 7, y - 1, question, 15, bold=True)
        text(ax, 37, y - 1, criterion, 14)
        text(ax, 79, y - 1, status, 14, color=OCHRE, bold=True)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(4, "Stage 1  /  Probe design", "Three readers test what the window adds",
                    evidence("Probe design", "PLAN.md"), evidence("Reader freeze", "docs/workshop_analysis_freeze.md", REPLICATION))
    for x, head, body in [
        (6, "Selected single", "One position from t−3 to t.\nChoose the offset on the\nselection split."),
        (36, "Shared weights", "Read all four positions with\none weight vector. Equivalent\nto reading their mean."),
        (66, "Separate weights", "Read all four positions with\nposition-specific weights.\nCan model distinct roles."),
    ]:
        box(ax, x, 43, 28, 29)
        text(ax, x + 1.5, 69, head, 17, color=TEAL, bold=True)
        text(ax, x + 1.5, 60, body, 15)
    point(ax, 6, 37, "Archived H1 control", "Best single plus three unrelated\npositions matches input count.")
    point(ax, 52, 37, "Held-out protocol", "Split by document, freeze the reader,\nscore once, bootstrap paired documents.")
    text(ax, 6, 14, "Pythia-160M layer 8, K=4 primary. Structural and entities are confirmatory. Language switching is descriptive.",
         13, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(5, "Stage 1  /  Archived evidence", "The original H1 verdict is inconclusive",
                    evidence("Archived verdict", "docs/stage1_results.md"), evidence("Recorded gaps", "results/stage1/gap.csv"))
    chart(fig, (0.18, 0.32, 0.38, 0.34), [
        ("Deduped", .018, .004, .032),
        ("Standard", .029, .015, .042),
    ], (-.005, .052), (0, .01, .02, .03, .04, .05), "Control-adjusted AUROC gain (95% CI)", threshold=.03)
    text(ax, 18, 71, "Structural commitments", 15, color=TEAL, bold=True)
    text(ax, 18, 23, "Standard +.029   ·   Deduped +.018   ·   Frozen bar .03", 13, color=OCHRE)
    point(ax, 62, 70, "Entities at ceiling", "Single AUROC ≈ .97 across\nmodel variants. Excluded\nby the frozen rule.")
    point(ax, 62, 46, "Language switching", "Single-position AUROC ≈ .95.\nThis behavior is descriptive.")
    text(ax, 6, 14, "The two archived model variants used the same test items. They provide a model-variant robustness check.",
         13, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(6, "Stage 1  /  Fresh COOK replication", "Shared weights lead on fresh structural pairs",
                    evidence("Paired results", "docs/workshop_results/paired.json", REPLICATION),
                    evidence("Analysis freeze", "docs/workshop_analysis_freeze.md", REPLICATION), pr(92))
    chart(fig, (0.14, 0.29, 0.39, 0.39), FRESH_AUROC, (.73, .86), (.74, .77, .80, .83, .86), "Held-out AUROC (95% CI)")
    box(ax, 58, 44, 36, 26)
    contrast, lo, hi = SHARED_MINUS_SEPARATE
    text(ax, 60, 66, "Shared − separate  /  primary", 15, color=TEAL, bold=True)
    text(ax, 60, 59, f"{contrast:+.4f}", 32, bold=True)
    text(ax, 60, 49, f"Paired 95% CI [{lo:.4f}, {hi:.4f}]", 14)
    text(ax, 58, 38, "Shared − selected single  +.0597\nSeparate − selected single  +.0420",
         15)
    text(ax, 6, 18, "4,000 records across splits. Held-out evaluation used 1,000 records from 500 documents.",
         14, color=MUTED)
    text(ax, 6, 13, "Branch evidence awaiting review. The archived H1 decision uses its original test and threshold.",
         13, color=OCHRE)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(7, "Stage 1  /  Interpretation", "Calibration limits what the probe can establish",
                    evidence("Calibration and controls", "docs/stage1_results.md"), pr(94),
                    evidence("Saved probe results", "results/stage1/gap.csv"))
    point(ax, 6, 72, "Power at the decision threshold",
          "Exploratory planted-gain checks passed on 0–21% of attempts at a true gain of .03.\n"
          "The pipeline estimated a negative gain even when the planted gain was zero.")
    point(ax, 6, 50, "Offset and model limits",
          "Fresh single readers use offsets 0–3 and select offset 3. A wider K sweep has\n"
          "an offset advantage under that baseline. The fresh result is one model variant.")
    point(ax, 6, 28, "AxBench negative control",
          "COOK run recorded adjusted G = −.058 [−.111, −.001]. PR #94 awaits review.\n"
          "The layer-0 subtraction rule was added after extraction and before probe fitting.",
          heading_color=OCHRE)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(8, "Stage 1  /  Ordering and compute", "Natural order cleared the epiplexity screen",
                    evidence("Five real seed pairs", "results/stage1/epiplexity.csv"), issue(16), issue(47))
    rhos = [float(row["rho"]) for row in epiplexity]
    mean = sum(rhos) / len(rhos)
    lo, hi = (float(epiplexity[0][key]) for key in ("ci_lo", "ci_hi"))
    rows = [(f"Seed {i}", rhos[i], None, None) for i in reversed(range(5))]
    rows.append(("Mean", mean, lo, hi))
    chart(fig, (0.12, 0.28, 0.43, 0.39), rows, (.06, .20), (.06, .10, .14, .18), "Relative loss-area difference ρ", threshold=.10)
    point(ax, 61, 70, "Measured result", f"Mean ρ = {mean:.3f}\n95% CI [{lo:.3f}, {hi:.3f}]")
    point(ax, 61, 48, "What was compared", "K=8 Conv-SAEs at 50M tokens\nper run, natural order versus\nwithin-window shuffle.")
    text(ax, 6, 17, "Registered result: GO for the Stage 3 grid. Resolve the calibration caveat and document the #47 decision.",
         13, color=MUTED)
    text(ax, 6, 12.7, "The i.i.d. Gaussian calibration missed its criterion. Epiplexity is a loss-curve heuristic for this learner.",
         13, color=OCHRE)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(9, "Temporal features", "Persistence and fixed-lag transitions",
                    evidence("Related work", "paper/related.tex"), issue(14), issue(15))
    point(ax, 6, 72, "Persistence baselines",
          "T-SAE encourages nearby high-level codes to stay similar. Persistent SAE models\n"
          "how activity in a feature carries forward along that feature’s direction.")
    point(ax, 6, 50, "Lag lift and context correction",
          "Measure how often feature j fires a fixed lag after feature i, relative to j’s\n"
          "base rate. Compare self-feature and high-lift cross-feature writes at equal size.")
    point(ax, 6, 28, "Evidence needed",
          "Co-persistence can produce lag lift in both directions. The implementation and\n"
          "shuffled null are in place. Real lag pairs and the matched test are pending.")
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(10, "Stage 2  /  Intervention", "Steering separates ordered effects from spread",
                    evidence("Steering design", "PLAN.md"), evidence("Judge runbook", "docs/stage2_judge.md"), issue(21))
    text(ax, 6, 72, "Add a schedule at consecutive residual-stream positions during generation.",
         17, bold=True)
    point(ax, 6, 61, "H2  Which schedule works best?",
          "Compare ordered window directions,\na repeated single direction, and a\npermuted schedule at equal total norm.")
    point(ax, 53, 61, "H3  Does the first slice propagate?",
          "Inject slice 0 alone. Compare later\nactivation changes to the planned later\nslices and a shuffled-direction null.")
    box(ax, 6, 19, 88, 15, SAND)
    text(ax, 8, 31, "Readout", 14, color=OCHRE, bold=True)
    text(ax, 21, 31, "Sweep intervention strength α. Score concept success and coherence.\n"
         "Injection and judge code exist. Real generations and scores are pending.", 15)
    text(ax, 6, 14, "The protocol also compares late-only injection, token-local SAE features, learned kernels and prompting.",
         13, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(11, "Stage 3  /  Architecture", "A sparse firing writes a motif forward in time",
                    evidence("Conv-SAE design", "PLAN.md"), evidence("Encoder and decoder", "src/stsae/models/conv_sae.py"), pr(123))
    text(ax, 6, 72, "Example with K=4", 14, color=TEAL, bold=True)
    for i, label in enumerate((r"$x_{s-3}$", r"$x_{s-2}$", r"$x_{s-1}$", r"$x_s$")):
        x = 6 + i * 10
        box(ax, x, 55, 8.5, 9)
        text(ax, x + 4.25, 61.6, label, 17, ha="center")
    arrow(ax, 45, 59.5, 50, 59.5)
    box(ax, 51, 55, 15, 9, SAND)
    text(ax, 58.5, 61.6, r"sparse code $z_s$", 13, bold=True, ha="center")
    arrow(ax, 67, 59.5, 72, 59.5)
    box(ax, 73, 55, 21, 9)
    text(ax, 83.5, 61.6, "D₀  D₁  D₂  D₃", 16, ha="center")
    text(ax, 6, 51, "Encoder reads through s", 14, color=MUTED)
    text(ax, 73, 51, "Writes at s through s+3", 13, color=MUTED)
    point(ax, 6, 39, "Training", "BatchTopK pools activations across\npositions. Overlapping decoder\nwrites are summed.")
    point(ax, 52, 39, "Inference", "One saved threshold acts on each\npre-activation. Future tokens cannot\nchange causal codes at s.")
    text(ax, 6, 13, "K=1 reduces to the independently implemented dense SAE. A separate check guards that identity.",
         13, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(12, "Stage 3  /  Matched comparison", "Keep scale, scored tokens and capacity fixed",
                    evidence("Grid", "configs/grid.yaml"), evidence("Accounting contract", "PLAN.md"), pr(124))
    point(ax, 6, 72, "Same input and target region",
          r"Drop the position-0 attention sink. Use $x_s = c\,h_{s+1}$ with fixed scale per cache." "\n"
          "Score the same 241 original token positions (15–255) after the shared burn-in.")
    point(ax, 6, 50, "Same parameter and write budgets",
          "Match the 16,384-atom baseline with floor(16,384/K) Conv-SAE atoms. Target 20/K\n"
          "active traces per position and require 18–22 measured writes on G for matched rows.")
    point(ax, 6, 28, "Same run budget",
          "36 configured rows at 150M tokens each. K=1, 2, 4, 6, 8 in the headline sweep.\n"
          "Report reconstruction quality, activity, temporal diagnostics and steering separately.")
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(13, "Delivery status", "What is built, and what has been measured",
                    evidence("Run inventory", "PENDING.md"), pr(123), pr(124), pr(95))
    rows = [
        ("Shared infrastructure", "Merged", "Position and scale contracts, data provenance, fixture and CI gates."),
        ("Stage 1 · Measurement", "Real runs", "Archived H1, saved K/layer sweeps and five real epiplexity pairs."),
        ("Fresh replication / control", "Review pending", "COOK structural run on its branch and AxBench control in PR #94."),
        ("Stage 2 · Intervention", "Scaffolding", "Norm controls, generation and judge code. Real steering is pending."),
        ("Stage 3 · Discovery", "CPU verified", "Threshold and K=1 gates plus export schema. Real grid is pending."),
    ]
    for y, (stage, status, body) in zip((71, 59, 47, 35, 23), rows):
        ax.hlines(y + 2, 6, 94, color=LINE, linewidth=0.8)
        text(ax, 6, y, stage, 14, bold=True)
        text(ax, 30, y, status, 13, color=OCHRE if "pending" in status else TEAL, bold=True)
        text(ax, 47, y, body, 13)
    text(ax, 6, 12, "Stage 2 and Stage 3 committed result CSVs contain example rows.", 13, color=OCHRE)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = frame(14, "Remaining work", "Two paths from here",
                    evidence("Submission checklist", "PENDING.md"), issue(53), issue(30), issue(29))
    point(ax, 6, 70, "Submission path",
          "1. Review and land the fresh replication.\n"
          "2. Finish calibration, strata and figures.\n"
          "3. Freeze results and verify the manuscript.\n"
          "    December 8 is the internal freeze target.")
    point(ax, 52, 70, "COOK experiment path",
          "1. Confirm quota and budget, then time smoke.\n"
          "2. Pass smoke FVE > .50 and run the matched grid.\n"
          "3. Verify K=1 on the full-size pair and score metrics.\n"
          "4. Export real kernels and evaluate steering.")
    box(ax, 6, 15, 88, 23, SAND)
    text(ax, 8, 35, "Required decisions", 15, color=OCHRE, bold=True)
    text(ax, 8, 28, "Record the #47 decision and freeze a prospective behavior before supervised steering.\n"
         "The original H2/H4 primary depended on entities receiving H1 support. Gemma is stretch.", 15)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    with (REPO / "results/stage1/epiplexity.csv").open() as handle:
        epiplexity = list(csv.DictReader(handle))
    assert len(epiplexity) == 5 and {row["decision"] for row in epiplexity} == {"go"}
    plt.rcParams["pdf.fonttype"] = 42
    with PdfPages(HERE / "project-update.pdf", metadata={
        "Title": "Sequence-level temporal sparse autoencoders",
        "Subject": "Project update as of December 1, 2026",
        "CreationDate": None,
    }) as pdf:
        build(pdf, epiplexity)


if __name__ == "__main__":
    main()
