from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import pytest
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.figures.stage2_arms import _figure, render
from analysis.make_tables import read_stage_csv, require_prompting_arm, stage_tables, table_stage_csv


def _arms_without_prompting(tmp_path: Path) -> Path:
    target = tmp_path / "stage2" / "arms.csv"
    target.parent.mkdir(parents=True)
    with (ROOT / "results/stage2/arms.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
        fields = rows[0].keys()
    with target.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(row for row in rows if row["arm"] != "8")
    return target


def test_prompting_reference_appears_in_panel_and_latex_table(tmp_path):
    rows = read_stage_csv(ROOT / "results", "stage2/arms.csv")
    table = table_stage_csv("stage2/arms.csv", rows)
    fig = _figure("entities", rows)
    panels = render(ROOT / "results", tmp_path)

    assert len(panels) == 1
    assert panels[0].suffix == ".png" and panels[0].exists()
    prompting = next(line for line in fig.axes[0].lines if line.get_label() == "Prompting, K=4")
    assert list(prompting.get_ydata()) == [0.72, 0.72]
    assert prompting.get_linestyle() == "--"
    plt.close(fig)
    prompting_row = next(row for row in rows if row["arm"] == "8")
    assert prompting_row["alpha"] == ""
    assert "8 & entities & 4 & -- & 0.7200" in table


def test_arms_table_states_total_norm_matching_for_arms_four_and_five():
    rows = read_stage_csv(ROOT / "results", "stage2/arms.csv")

    table = table_stage_csv("stage2/arms.csv", rows)

    assert "Primary arms 3--5 match total schedule Frobenius norm" in table
    assert "arm 4's slice-0 L2 norm is $\\sqrt{K}$ times arm 3's" in table


def test_arm_six_is_present_in_the_stage_two_csv_example():
    rows = read_stage_csv(ROOT / "results", "stage2/arms.csv")
    arm_six = [row for row in rows if row["arm"] == "6"]

    assert len(arm_six) == 1
    assert arm_six[0]["git_sha"] == "example"


def test_panel_refuses_missing_prompting_arm_with_behavior_named(tmp_path):
    _arms_without_prompting(tmp_path)

    with pytest.raises(SystemExit, match=r"missing arm 8 \(prompting\).*entities, K=4"):
        render(tmp_path, tmp_path / "figures")


def test_latex_table_refuses_missing_prompting_arm_with_behavior_named(tmp_path):
    _arms_without_prompting(tmp_path)
    shutil.copyfile(ROOT / "results/stage2/regeneration.csv", tmp_path / "stage2/regeneration.csv")

    with pytest.raises(SystemExit, match=r"missing arm 8 \(prompting\).*entities, K=4"):
        stage_tables(tmp_path, 2)


def test_prompting_arm_cannot_have_alpha_or_auc():
    rows = read_stage_csv(ROOT / "results", "stage2/arms.csv")
    prompting = next(row for row in rows if row["arm"] == "8")
    prompting["alpha"] = "1.0"

    with pytest.raises(SystemExit, match=r"arm 8 \(prompting\) must have blank alpha and auc"):
        require_prompting_arm(rows)
