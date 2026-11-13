import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from stsae.steer.kernel_arm import assert_kernel_window_k

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_k_consistency", ROOT / "analysis" / "check_k_consistency.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def _make_result_set(root, kernel_k=4, gap_rows=None, arm_rows=None):
    if gap_rows is None:
        gap_rows = [["entities", 8, 4]]
    if arm_rows is None:
        arm_rows = [[3, "entities", 4], [7, "entities", 4]]

    _write_csv(root / "stage1/gap.csv", ["behavior", "layer", "K"], gap_rows)
    _write_csv(root / "stage2/arms.csv", ["arm", "behavior", "K"], arm_rows)
    meta = root / "stage3/kernels/run-1/meta.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"K": kernel_k}))


def test_alignment_accepts_consistent_headline_rows_and_ignores_other_rows(tmp_path):
    _make_result_set(
        tmp_path,
        gap_rows=[
            ["entities", 0, 4],  # sanity layer, not the headline row
            ["entities", 8, 2],  # descriptive K, not the primary K
            ["structural", 8, 4],  # another behavior
            ["entities", 8, 4],
            ["entities", 8, 4],  # repeated rows are fine when K is unchanged
        ],
        arm_rows=[
            [2, "entities", 6],  # other arm
            [3, "entities", 4],
            [7, "entities", 4],
            [7, "entities", 4],  # repeated α/seed rows are fine
            [3, "structural", 8],  # another behavior
        ],
    )

    assert MODULE.check(tmp_path, "entities", "run-1") == (4, 4, 4)
    assert_kernel_window_k("entities", 4, 4)


def test_alignment_error_reports_all_three_values_when_exported_kernel_differs(tmp_path):
    _make_result_set(tmp_path, kernel_k=6)

    with pytest.raises(
        ValueError,
        match=r"K mismatch for entities: stage1 gap=4, stage3 kernel=6, stage2 arms=4",
    ):
        MODULE.check(tmp_path, "entities", "run-1")


def test_alignment_error_lists_all_stages_when_stage2_arms_use_different_ks(tmp_path):
    _make_result_set(tmp_path, arm_rows=[[3, "entities", 4], [7, "entities", 6]])

    with pytest.raises(
        ValueError,
        match=r"stage1 gap=4, stage3 kernel=4, stage2 arms=\[4, 6\]",
    ):
        MODULE.check(tmp_path, "entities", "run-1")


def test_alignment_error_names_all_stages_when_primary_gap_row_is_missing(tmp_path):
    _make_result_set(tmp_path, gap_rows=[["structural", 8, 4]])

    with pytest.raises(
        ValueError,
        match=r"stage1 gap=\[\], stage3 kernel=4, stage2 arms=4",
    ):
        MODULE.check(tmp_path, "entities", "run-1")


def test_alignment_cli_reports_success(tmp_path, monkeypatch, capsys):
    _make_result_set(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["check_k_consistency.py", "--results", str(tmp_path), "--behavior", "entities", "--kernel-id", "run-1"],
    )

    MODULE.main()

    assert capsys.readouterr().out == "K alignment OK for entities: stage1=4, stage3=4, stage2=4\n"


def test_kernel_window_guard_accepts_matching_width():
    assert_kernel_window_k("entities", 4, 4)


def test_kernel_window_guard_rejects_different_width_with_context():
    with pytest.raises(
        ValueError,
        match=r"K mismatch for entities: behavior window K=4, exported kernel K=6",
    ):
        assert_kernel_window_k("entities", 4, 6)
