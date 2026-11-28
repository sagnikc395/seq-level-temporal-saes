"""#13 gate (as reworded in the PR): the figure plots exactly the CSV cells, and refuses a behavior with no row at the primary K.

Known answer: panel_data returns the CSV's G and CI cells unchanged.  Must fail: a behavior without a K = 4 row is refused.
The rendering test needs matplotlib and is skipped where it is missing (it runs in CI).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.figures.stage1_gap import panel_data  # noqa: E402

COLS = ["behavior", "layer", "K", "G", "S", "D_L8", "select_best_single", "ci_lo", "ci_hi", "raw_p", "holm_p", "n_bootstrap", "verdict", "git_sha"]


def _row(b, k, g, lo, hi, layer=8):
    return dict(zip(COLS, [b, layer, k, g, 0.0, g, 0.8, lo, hi, 0.01, 0.02, 10000, "inconclusive", "example"]))


def _write(path, rows):
    (path / "stage1").mkdir(parents=True, exist_ok=True)
    with (path / "stage1" / "gap.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)


def test_known_answer_plotted_values_are_the_csv_cells():
    rows = [_row("structural", 2, "0.010", "-0.004", "0.024"), _row("structural", 4, "0.0287", "0.0150", "0.0421"), _row("structural", 6, "0.02", "0.0", "0.04"),
            _row("entities", 4, "-0.04", "-0.064", "-0.019"), _row("entities", 4, "9", "9", "9", layer=0)]
    d = panel_data(rows)
    assert [p["K"] for p in d[("structural", 8)]] == [2.0, 4.0, 6.0]                # sorted by K
    k4 = [p for p in d[("structural", 8)] if p["K"] == 4.0][0]
    assert (k4["G"], k4["ci_lo"], k4["ci_hi"]) == (0.0287, 0.0150, 0.0421)
    assert len(d[("entities", 8)]) == 1 and ("entities", 0) not in d                  # the layer-0 sanity row is not drawn


def test_must_fail_behavior_without_a_primary_k_row_is_refused():
    with pytest.raises(SystemExit, match="primary K"):
        panel_data([_row("structural", 2, "0.01", "0", "0.02"), _row("structural", 6, "0.02", "0", "0.04")])
    with pytest.raises(SystemExit, match="layer 4"):                                       # a layer with no K = 4 row is refused too
        panel_data([_row("structural", 4, "0.0287", "0.015", "0.042"), _row("structural", 6, "0.01", "0", "0.02", layer=4)])


def test_figure_draws_the_csv_cells_and_the_bar(tmp_path):
    pytest.importorskip("matplotlib")
    from analysis.figures.stage1_gap import draw, render

    rows = [_row("structural", 4, "0.0287", "0.0150", "0.0421"), _row("structural", 4, "0.0185", "0.0039", "0.0331", layer=4),
            _row("entities", 4, "-0.04", "-0.064", "-0.019")]
    fig = draw(panel_data(rows))
    by_title = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}
    s8 = by_title["structural, layer 8"].lines[0]
    assert list(s8.get_xdata()) == [4.0] and list(s8.get_ydata()) == [0.0287]
    assert list(by_title["structural, layer 4"].lines[0].get_ydata()) == [0.0185]
    assert 0.03 in [l.get_ydata()[0] for l in by_title["structural, layer 8"].lines[1:]]      # the pass bar is in every drawn panel
    assert by_title["entities, layer 8"].lines[0].get_ydata()[0] == -0.04
    assert fig.axes[0].get_title() == "entities, layer 8"                                        # the headline layer comes first
    _write(tmp_path, rows)
    assert render(tmp_path, tmp_path / "fig").stat().st_size > 1000


def test_descriptive_points_are_hollow_and_the_verdict_point_is_filled():
    """known answer: a blank verdict (K = 2, 6, 8, other layers) draws hollow so it cannot be read as a gated result; the verdict row draws filled."""
    pytest.importorskip("matplotlib")
    from analysis.figures.stage1_gap import draw

    desc = _row("structural", 8, "0.067", "0.052", "0.082")
    desc["verdict"] = ""
    fig = draw(panel_data([_row("structural", 4, "0.0287", "0.0150", "0.0421"), desc]))
    ax = next(a for a in fig.axes if a.get_title() == "structural, layer 8")
    faces = {tuple(l.get_xdata()): l.get_markerfacecolor() for l in ax.lines if l.get_marker() == "o"}
    assert faces[(4.0,)] == "C0" and faces[(8.0,)] == "white"
