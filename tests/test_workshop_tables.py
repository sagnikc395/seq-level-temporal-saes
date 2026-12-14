"""#98 and #99.

known answer: the 2026-11-11 shards reproduce calib_summary.json; one cell recomputed by hand from the AUROCs; archived structural G is +0.0287 / +0.0181.
must fail: an un-flipped S, a fixture path, and repeats of one direction treated as independent directions.
"""
import json
import statistics as st
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.workshop_tables import CALIB, NEWER, check_archived, headline_shards, load_shards, main_table, refuse_fixture, shared_minus_separate, summarise


def test_unflipped_sign_and_fixture_are_refused():
    assert shared_minus_separate(-0.0164, 0.813, 0.7966) == pytest.approx(0.0164)
    with pytest.raises(ValueError, match="sign"):
        shared_minus_separate(+0.0164, 0.813, 0.7966)
    with pytest.raises(ValueError, match="fixture"):
        refuse_fixture(ROOT / "results" / "dummy-conv" / "metrics.json")


def test_archived_shards_reproduce_the_summary_and_one_cell_by_hand():
    shards = load_shards(ROOT)
    assert check_archived(ROOT, shards) == 12
    reps = json.loads((ROOT / CALIB / "calib_B_avg_0.05_s1.json").read_text())["reps"]
    by_hand = reps[0]["auroc"]["wu"] - reps[0]["auroc"][f"s{reps[0]['tau_star']}"]
    assert by_hand == pytest.approx(reps[0]["G"], abs=1e-12)


def test_directions_not_repeats_are_the_unit_and_avgdir_has_one():
    rows = {(r["planting"], r["target_gap"]): r for r in summarise({k: v for k, v in load_shards(ROOT).items() if k not in NEWER})}
    assert (rows[("avg", 0.03)]["directions"], rows[("avg", 0.03)]["repeats"]) == (12, 48)
    assert (rows[("avgdir", 0.03)]["directions"], rows[("avgdir", 0.03)]["repeats"]) == (1, 48)
    assert rows[("avgdir", 0.03)]["G_sd_directions"] == ""
    assert (rows[("twodir", 0.03)]["directions"], rows[("twodir", 0.03)]["repeats"]) == (12, 48)
    assert ("one position", 0.0) in rows and ("twodir", 0.0) not in rows


def test_main_table_archived_values_are_not_negated():
    t = {r["quantity"]: r for r in main_table(ROOT)}
    assert t["G_registered"]["original_standard"] == "+0.0287" and t["G_registered"]["original_deduped"] == "+0.0181"
    assert t["shared_minus_separate"]["fresh_deduped"] == "+0.0177" and t["shared_minus_separate_ci"]["fresh_deduped"] == "[+0.0084, +0.0270]"
    assert float(t["shared_minus_separate"]["original_deduped"]) > 0


def test_newer_shards_are_quoted_only_if_the_rerun_matches(tmp_path):
    quoted, matched = headline_shards(ROOT)
    assert matched and NEWER <= set(quoted)                                  # known answer: the committed rerun matches
    wrong = json.loads((ROOT / "docs/stage1_evidence/issue-98/calib_check_avg_0_s0_r2.json").read_text())
    wrong["reps"][0]["G"] += 1e-6
    (tmp_path / "rerun.json").write_text(json.dumps(wrong))
    quoted, matched = headline_shards(ROOT, tmp_path / "rerun.json")
    assert not matched and not NEWER & set(quoted)                           # must fail: a mismatch drops them
