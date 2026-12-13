"""Known answer and must-fail for the two home-made statistics."""
import numpy as np
from sklearn.metrics import roc_auc_score
from probe_conv import bh, weighted_aucs


def test_weighted_auc_matches_sklearn_with_ties():
    g = np.random.default_rng(1)
    s = g.integers(0, 5, 60).astype(float); y = g.integers(0, 2, 60); W = g.integers(0, 4, (20, 60)).astype(float)
    want = [roc_auc_score(y, s, sample_weight=w) for w in W]
    assert np.allclose(weighted_aucs(s, y, W), want)
    assert not np.allclose(weighted_aucs(s + 100 * y, y, W), want)          # must-fail: a perfect score is a different number


def test_bh():
    assert np.allclose(bh([0.01, 0.04, 0.03, 0.5]), [0.04, 0.0533333333, 0.0533333333, 0.5])
