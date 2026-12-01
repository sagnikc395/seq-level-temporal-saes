"""#14 gate: lag lift C_ij(tau) over SAE codes, with a within-window shuffled null.

Known answer: a planted pair (j fires 3 after i, in every window) ranks first at tau = 3 with lift exactly L - 3, the hand-computed value.
Must fail: self-pairs are never reported; an always-on feature has lift exactly 1; a pair split across a window boundary is not counted;
a lag the window cannot hold is refused.  The closed-form null mean equals a full enumeration of the shuffles.
Co-persistent features (on together for 20 tokens) have the same lift both ways: the null does not tell order from persistence.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from stsae.measure.lag_lift import expected_count, high_lift_pairs, lag_counts, lag_lift, window_codes, window_cooccurrence

N, L, M = 60, 40, 6


def planted(seed=0):
    rng = np.random.default_rng(seed)
    c = rng.random((N, L, M)) < 0.2                   # features 2..5: noise at 20%
    c[:, :, 0], c[:, :, 1] = False, False
    c[:, 5, 0] = True                                  # i
    c[:, 8, 1] = True                                  # j, 3 later
    c[:, :, 5] = True                                  # feature 5 fires everywhere
    return c


def batches_of(c):
    return lambda: iter([c[k : k + 20] for k in range(0, len(c), 20)])


def test_known_answer_planted_pair_ranks_first_with_hand_lift():
    c = planted()
    rows = high_lift_pairs(batches_of(c), M)
    top = rows[0]
    assert (top["i"], top["j"], top["tau"]) == (0, 1, 3) and top["q"] < 1e-6
    assert top["n_cooccur"] == N
    lift = {(r["i"], r["j"], r["tau"]): r["lift"] for r in rows}[(0, 1, 3)]
    assert lift == pytest.approx(L - 3)                # (N/N) / (N / (N * (L - 3)))
    assert max(r["lift"] for r in rows) == pytest.approx(L - 3)


def test_must_fail_self_pairs_excluded_and_always_on_feature_has_lift_one():
    rows = high_lift_pairs(batches_of(planted()), M)
    assert all(r["i"] != r["j"] for r in rows)
    for tau in (1, 3):
        d = lag_lift(batches_of(planted()), M, tau)
        on = (d["i"] == 5) | (d["j"] == 5)
        assert on.any() and np.allclose(d["lift"][on], 1.0)       # exactly 1, not just near it


def test_must_fail_pair_across_a_window_boundary_is_not_counted():
    c = np.zeros((2, 5, 2), bool)
    c[0, 4, 0] = True                                  # i on the last position of window 0
    c[1, 0, 1] = True                                  # j on the first position of window 1
    nij, *_ = lag_counts(lambda: iter([c]), 2, 1)
    assert nij[0, 1] == 0


def test_must_fail_lag_longer_than_the_window():
    with pytest.raises(ValueError, match="no lag"):
        lag_counts(lambda: iter([np.zeros((1, 3, 2), bool)]), 2, 3)


def test_closed_form_null_mean_equals_enumeration_of_all_shuffles():
    Lw, tau = 5, 1
    w1 = np.zeros((Lw, 2), bool); w1[[0, 1], 0] = True; w1[[1, 2], 1] = True      # c_i = 2, c_j = 2, c_ij = 1
    w2 = np.zeros((Lw, 2), bool); w2[0, 0] = True; w2[3, 1] = True                # c_i = 1, c_j = 1, c_ij = 0

    def mean_n_ij(w):
        tot = [sum(w[p[t], 0] and w[p[t + tau], 1] for t in range(Lw - tau)) for p in itertools.permutations(range(Lw))]
        return float(np.mean(tot))

    ctc, xtx, L0 = window_cooccurrence(lambda: iter([np.stack([w1, w2])]), 2)
    assert (ctc[0, 1], xtx[0, 1], L0) == (2 * 2 + 1 * 1, 1, Lw)
    assert expected_count(ctc[0, 1], xtx[0, 1], L0, tau) == pytest.approx(mean_n_ij(w1) + mean_n_ij(w2))      # 0.6 + 0.2


def test_co_persistent_pair_has_the_same_lift_both_ways():
    c = np.zeros((N, L, 2), bool)
    c[:, 10:30, :] = True                              # both features on together for 20 tokens
    d = lag_lift(batches_of(c), 2, 1)
    k = (d["i"] == 0) & (d["j"] == 1)
    assert d["lift"][k][0] > 1.5 and d["lift"][k][0] == pytest.approx(d["lift_ji"][k][0])


def test_window_codes_runs_the_inference_path_on_G():
    import torch

    from stsae.eval.core import load_run
    model, _ = load_run("results/dummy-batchtopk-K1-M512-k20-s0")
    assert float(model.threshold) > 0                                       # the dummy's own threshold is 0.1: the inference path
    codes = window_codes(model, torch.randn(2, 255, 768))
    assert codes.dtype == bool and codes.shape == (2, 241, 512)             # SAE index s = 0..254 (255 positions, sink dropped); G = s >= 14: 241 positions


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fdr_data_without_order_gives_no_discoveries(seed):
    """The #14 FDR must-fail: many rare iid features, no order at all, so no pair may reach q < Q_FDR (E near 5-15 is where a filter on the observed count would leak)."""
    from stsae.measure.lag_lift import Q_FDR

    rng = np.random.default_rng(seed)
    Mn, Nn, Ln = 200, 400, 40
    rates = rng.uniform(0.005, 0.03, size=Mn)
    c = rng.random((Nn, Ln, Mn)) < rates
    rows = high_lift_pairs(batches_of(c), Mn, taus=(1, 2, 3))
    assert len(rows) > 1000                                           # the test is only meaningful with a large candidate set
    assert min(r["q"] for r in rows) >= Q_FDR, sorted(r["q"] for r in rows)[:5]


def test_window_codes_use_relu_when_threshold_is_zero():
    import torch

    from stsae.eval.core import load_run
    from stsae.positions import g_region

    model, _ = load_run("results/dummy-batchtopk-K1-M512-k20-s0")
    model.threshold.zero_()
    x = torch.randn(1, 255, 768)
    expected = (model.encode_pre(x)[..., g_region(x.shape[1], 8)] > 0).transpose(1, 2).numpy()
    np.testing.assert_array_equal(window_codes(model, x), expected)


def test_shuffled_null_mean_and_spread_match_the_closed_form():
    """Justifies the Poisson tail: over many shuffles of sparse codes, n_ij has mean E (closed form) and variance close to E."""
    from stsae.measure.lag_lift import shuffled_null

    rng = np.random.default_rng(5)
    c = rng.random((300, 40, 4)) < np.array([0.03, 0.03, 0.02, 0.05])
    ctc, xtx, L0 = window_cooccurrence(batches_of(c), 4)
    i, j = np.array([0, 2]), np.array([1, 3])
    e = np.array([expected_count(ctc[a, b], xtx[a, b], L0, 2) for a, b in zip(i, j)])
    null = shuffled_null(batches_of(c), 4, 2, i, j, R=300, seed=1)
    assert null.mean(axis=0) == pytest.approx(e, rel=0.1)
    assert null.var(axis=0, ddof=1) == pytest.approx(e, rel=0.35)           # variance of a rare-event count is about its mean


def test_write_pairs_has_exactly_the_ticket_columns(tmp_path):
    from stsae.measure.lag_lift import write_pairs

    rows = high_lift_pairs(batches_of(planted()), M)
    n = write_pairs(rows, tmp_path / "lag_pairs.csv")
    header = (tmp_path / "lag_pairs.csv").read_text().splitlines()[0]
    assert header == "i,j,tau,lift,n_cooccur,z,q" and n >= 1
