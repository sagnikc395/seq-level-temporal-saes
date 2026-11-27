"""#12: saved gap.py output -> results/stage1/gap.csv rows.

Known answer: the committed raw run for the non-deduped model gives structural G = +0.0287 with CI [0.0150, 0.0421],
entities excluded (ceiling), langswitch not in the CSV; the CSV passes make_tables' schema check and the LaTeX cells equal the CSV cells.
Must fail: a JSON that is not an analyze_gap output, and duplicate (behavior, layer, K, seed) rows, are refused.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from stsae.measure.gap import PRIMARY_K
from stsae.measure.gap_csv import COLUMNS, check_unique, rows_from_json, write_csv

ROOT = Path(__file__).resolve().parents[1]
RAW_A = ROOT / "docs/stage1_evidence/raw/gap_A_v1_20261109.json"


def _make_tables():
    spec = importlib.util.spec_from_file_location("make_tables", ROOT / "analysis/make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_known_answer_from_committed_raw_run():
    rows = {r["behavior"]: r for r in rows_from_json(RAW_A, "f5f67f1")}
    s = rows["structural"]
    assert s["K"] == PRIMARY_K == 4 and s["layer"] == 8 and s["n_bootstrap"] == 10000 and s["n_tests"] == 2
    assert round(s["G"], 4) == 0.0287 and round(s["ci_lo"], 4) == 0.0150 and round(s["ci_hi"], 4) == 0.0421
    assert s["verdict"] == "inconclusive"            # passed=False and nothing is excluded: the family status
    assert rows["entities"]["verdict"] == "excluded"  # best single 0.9746 >= 0.97
    assert "langswitch" not in rows           # not in the confirmatory family: no verdict value for it in SCHEMA.md


def test_csv_passes_schema_and_latex_is_the_csv(tmp_path):
    out = tmp_path / "stage1"
    out.mkdir()
    write_csv(rows_from_json(RAW_A, "f5f67f1"), out / "gap.csv")
    mt = _make_tables()
    rows = mt.read_stage_csv(tmp_path, "stage1/gap.csv")                 # the frozen-schema check
    assert list(csv.DictReader((out / "gap.csv").open()).fieldnames) == COLUMNS
    tex = mt.table_stage_csv("stage1/gap.csv", rows)
    for r in rows:
        for col in ("G", "ci_lo", "ci_hi"):
            assert r[col] in tex                                           # cells are copied verbatim


def test_must_fail_not_an_analyze_gap_output(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text(json.dumps({"B": 10000}))
    with pytest.raises(ValueError, match="analyze_gap"):
        rows_from_json(bad, "f5f67f1")


def test_must_fail_duplicate_rows():
    a = rows_from_json(RAW_A, "f5f67f1")
    b = rows_from_json(ROOT / "docs/stage1_evidence/raw/gap_B_v1_20261109_dd.json", "f5f67f1")
    check_unique(a)
    with pytest.raises(ValueError, match="duplicate"):
        check_unique(a + b)                   # the two model variants share (behavior, layer, K, seed): never pooled into one CSV
