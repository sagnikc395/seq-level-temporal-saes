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
    assert [p["K"] for p in d["structural"]] == [2.0, 4.0, 6.0]                    # sorted, layer-8 only
    k4 = [p for p in d["structural"] if p["K"] == 4.0][0]
    assert (k4["G"], k4["ci_lo"], k4["ci_hi"]) == (0.0287, 0.0150, 0.0421)
    assert len(d["entities"]) == 1                                                    # the layer-0 row is not drawn


def test_must_fail_behavior_without_a_primary_k_row_is_refused():
    with pytest.raises(SystemExit, match="primary K"):
        panel_data([_row("structural", 2, "0.01", "0", "0.02"), _row("structural", 6, "0.02", "0", "0.04")])


def test_figure_draws_the_csv_cells_and_the_bar(tmp_path):
    pytest.importorskip("matplotlib")
    from analysis.figures.stage1_gap import draw, render

    rows = [_row("structural", 4, "0.0287", "0.0150", "0.0421"), _row("entities", 4, "-0.04", "-0.064", "-0.019")]
    fig = draw(panel_data(rows))
    by_title = {ax.get_title().split(" ")[0]: ax for ax in fig.axes}
    line = by_title["structural"].lines[0]                                           # the errorbar's point line
    assert list(line.get_xdata()) == [4.0] and list(line.get_ydata()) == [0.0287]
    assert 0.03 in [l.get_ydata()[0] for l in by_title["structural"].lines[1:]]      # the pass bar is in every panel
    assert by_title["entities"].lines[0].get_ydata()[0] == -0.04
    _write(tmp_path, rows)
    assert render(tmp_path, tmp_path / "fig").stat().st_size > 1000
