"""#21's gate: a known-answer AUC, and the sweeps the AUC code must refuse."""

from __future__ import annotations

import pytest

from stsae.steer.sweep import COLUMNS, PROMPTING_ARM, success_coherence_auc, sweep_alpha

ALPHAS = (0.0, 2.0, 4.0, 8.0)


def _record(arm, alpha, doc, success, *, fluency=0.9, seed=0, behavior="entities", K=4, **extra):
    return {
        "text": "a" * 40,
        "token_ids": list(range(40)),
        "span": [20, 24],
        "label": True,
        "behavior": behavior,
        "doc_id": doc,
        "arm": arm, "K": K, "alpha": alpha, "seed": seed,
        "success": success, "fluency": fluency,
        "judge_id": "qwen2.5-3b-instruct@3ca5f5b",
        **extra,
    }


def _ramp(arm, *, docs=("d0", "d1"), slope=1 / 8, **extra):
    """An arm whose success is a known linear function of alpha: slope * alpha."""
    return [
        _record(arm, alpha, doc, slope * alpha, **extra)
        for alpha in ALPHAS
        for doc in docs
    ]


def test_linear_arm_reproduces_the_hand_computed_auc():
    # success = alpha/8 over alpha in [0, 8]: the mean of a 0->1 ramp is 0.5.
    assert success_coherence_auc(ALPHAS, [a / 8 for a in ALPHAS]) == pytest.approx(0.5)

    rows = sweep_alpha(_ramp(3), n_bootstrap=64, git_sha="test")

    assert [row["alpha"] for row in rows] == list(ALPHAS)
    assert all(tuple(row) == COLUMNS for row in rows)
    assert all(row["auc"] == pytest.approx(0.5) for row in rows)
    assert all(row["n_tests"] == 1 and row["n_bootstrap"] == 64 for row in rows)
    # Every completion has the same success at a given alpha, so the curve --
    # and its interval -- cannot move under resampling.
    assert all(row["ci_lo"] == pytest.approx(0.5) and row["ci_hi"] == pytest.approx(0.5) for row in rows)


def test_prompting_arm_keeps_its_scores_without_an_alpha_or_an_auc():
    records = _ramp(3) + [
        _record(PROMPTING_ARM, 0.0, "d0", 0.72, fluency=0.91),
        _record(PROMPTING_ARM, 0.0, "d1", 0.72, fluency=0.91),
    ]

    prompting = [row for row in sweep_alpha(records, n_bootstrap=16, git_sha="test") if row["arm"] == 8]

    assert len(prompting) == 1
    assert prompting[0]["success"] == pytest.approx(0.72)
    assert prompting[0]["fluency"] == pytest.approx(0.91)
    assert all(prompting[0][blank] == "" for blank in ("alpha", "auc", "ci_lo", "ci_hi", "n_bootstrap"))


def test_two_arms_make_a_family_of_two():
    rows = sweep_alpha(_ramp(2, slope=1 / 16) + _ramp(3), n_bootstrap=16, git_sha="test")

    assert {row["n_tests"] for row in rows} == {2}
    assert {row["arm"]: row["auc"] for row in rows} == {
        2: pytest.approx(0.25), 3: pytest.approx(0.5),
    }
    primary = [row for row in rows if row["arm"] == 3]
    assert all(row["auc_delta"] == pytest.approx(0.25) for row in primary)
    assert all(row["delta_ci_lo"] == pytest.approx(0.25) for row in primary)
    assert all(row["delta_ci_hi"] == pytest.approx(0.25) for row in primary)


def test_paired_auc_interval_pools_seed_and_prompt_units():
    records = (
        _ramp(2, seed=0, slope=0.0)
        + _ramp(3, seed=0, slope=1 / 32)
        + _ramp(2, seed=1, slope=0.0)
        + _ramp(3, seed=1, slope=3 / 32)
    )

    rows = sweep_alpha(records, n_bootstrap=500, git_sha="test")
    primary = [row for row in rows if row["arm"] == 3]

    assert {row["seed"] for row in primary} == {0, 1}
    assert all(row["auc_delta"] == pytest.approx(0.25) for row in primary)
    assert all(0.125 <= row["delta_ci_lo"] < 0.25 for row in primary)
    assert all(0.25 < row["delta_ci_hi"] <= 0.375 for row in primary)


def test_paired_auc_contrast_rejects_different_prompts():
    control = _ramp(2, docs=("d0",))
    window = _ramp(3, docs=("d1",))
    with pytest.raises(ValueError, match="arms 2 and 3 scored different prompts"):
        sweep_alpha(control + window, n_bootstrap=16, git_sha="test")

    seed_0 = _ramp(2, docs=("d0",), seed=0) + _ramp(3, docs=("d0",), seed=0)
    seed_1 = _ramp(2, docs=("d1",), seed=1) + _ramp(3, docs=("d1",), seed=1)
    with pytest.raises(ValueError, match="seed runs scored different prompts"):
        sweep_alpha(seed_0 + seed_1, n_bootstrap=16, git_sha="test")


def test_one_operating_point_is_refused():
    with pytest.raises(ValueError, match="at least two distinct alphas"):
        success_coherence_auc([4.0], [0.5])


def test_arms_on_different_alpha_grids_are_refused():
    narrow = [_record(2, alpha, "d0", 0.5) for alpha in (0.0, 2.0, 4.0)]

    with pytest.raises(ValueError, match=r"arm 3.*alpha grid .* differs from arm 2's"):
        sweep_alpha(_ramp(3, docs=("d0",)) + narrow, n_bootstrap=16, git_sha="test")


def test_different_completion_counts_are_refused():
    uneven = _ramp(3) + [_record(3, 8.0, "d2", 1.0)]

    with pytest.raises(ValueError, match=r"alpha=8.0 was graded on 3 completions"):
        sweep_alpha(uneven, n_bootstrap=16, git_sha="test")


def test_a_sweep_without_the_clean_point_is_refused():
    with pytest.raises(ValueError, match=r"alpha=0 \(the clean-generation point\) is missing"):
        sweep_alpha([_record(3, alpha, "d0", 0.5) for alpha in (2.0, 4.0)], n_bootstrap=16, git_sha="test")


def test_synthetic_records_cannot_reach_the_results_csv():
    with pytest.raises(ValueError, match="synthetic behavior records"):
        sweep_alpha(_ramp(3, synthetic=True), n_bootstrap=16, git_sha="test")


def test_a_span_in_the_burn_in_is_dropped_before_grading():
    inside = _ramp(3, docs=("d0",))
    burn_in = [dict(record, doc_id="d9", span=[2, 6]) for record in inside]

    rows = sweep_alpha(inside + burn_in, n_bootstrap=16, git_sha="test")

    assert all(row["auc"] == pytest.approx(0.5) for row in rows)
