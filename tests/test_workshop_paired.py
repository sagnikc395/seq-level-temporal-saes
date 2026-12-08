"""workshop_paired: paired document bootstrap of reader AUROC contrasts.

known answer: a planted shared-reader advantage gives a positive shared-minus-separate contrast whose interval excludes 0, and the AUROC equals a hand value.
must fail: when all three readers are the same noise, the interval for every contrast contains 0; resampling keeps both members of a pair together.
"""
import numpy as np
import pytest

from stsae.measure.workshop_paired import auroc, bootstrap, contrasts


def _data(n_docs=200, seed=0, shared_gain=0.0):
    rng = np.random.default_rng(seed)
    y = np.repeat([1, 0], n_docs)                       # each document contributes one record per class
    cluster = np.concatenate([np.arange(n_docs), np.arange(n_docs)]).astype(str)
    base = rng.normal(size=2 * n_docs)
    r = {"single": base + 0.5 * y + rng.normal(size=2 * n_docs) * 0.3,
         "separate": base + 0.5 * y + rng.normal(size=2 * n_docs) * 0.3,
         "shared": base + (0.5 + shared_gain) * y + rng.normal(size=2 * n_docs) * 0.3}
    return y, r, cluster


def test_auroc_hand_value_and_ties():
    assert auroc(np.array([1, 1, 0, 0]), np.array([0.9, 0.4, 0.5, 0.1])) == 0.75
    assert auroc(np.array([1, 0]), np.array([0.5, 0.5])) == 0.5


def test_planted_advantage_is_found():
    y, r, c = _data(shared_gain=1.0)
    out = bootstrap(y, r, c, np.arange(len(y)), B=300, seed=1)
    assert out["shared_minus_separate"]["ci_lo"] > 0 and out["shared_minus_single"]["ci_lo"] > 0


def test_equal_readers_interval_contains_zero():
    y, r, c = _data(shared_gain=0.0)
    out = bootstrap(y, r, c, np.arange(len(y)), B=300, seed=1)
    for k in ("shared_minus_separate", "shared_minus_single", "separate_minus_single"):
        assert out[k]["ci_lo"] < 0 < out[k]["ci_hi"], k


def test_documents_are_resampled_whole():
    """each document appears in both classes, so any document resample is class balanced; the point estimate equals the unresampled contrast."""
    y, r, c = _data()
    out = bootstrap(y, r, c, np.arange(len(y)), B=50, seed=2)
    assert out["n_documents"] == 200 and out["n_records"] == 400
    assert abs(out["shared_minus_separate"]["point"] - contrasts(y, r, np.arange(len(y)))["shared_minus_separate"]) < 1e-12


def test_record_level_resampling_is_refused():
    y, r, _ = _data()
    with pytest.raises(ValueError, match="unequal label counts"):
        bootstrap(y, r, np.arange(len(y)).astype(str), np.arange(len(y)), B=10, seed=0)
