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
from conftest import FIXTURE_RESULTS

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
    model, _ = load_run(str(FIXTURE_RESULTS / "dummy-batchtopk-K1-M512-k20-s0"))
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

    model, _ = load_run(str(FIXTURE_RESULTS / "dummy-batchtopk-K1-M512-k20-s0"))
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


# ---- ordered_pairs (#15): order, not only co-occurrence ----

def _ordered_fixture(seed=0, B=400, L=64, M=12):
    rng = np.random.default_rng(seed)
    c = rng.random((B, L, M)) < 0.03
    for b in range(B):
        for t in np.where(c[b, :, 0])[0]:
            if t + 2 < L:
                c[b, t + 2, 1] = True                      # 0 -> 1 at lag 2: ordered
        if rng.random() < 0.3:
            s = rng.integers(0, L - 10)
            c[b, s : s + 10, 2] = True                     # 2 and 3 switch on together for 10 tokens: persistence, not order
            c[b, s : s + 10, 3] = True
    return c


def _chunks(c, n=100):
    return lambda: iter([c[k : k + n] for k in range(0, len(c), n)])


def test_ordered_pairs_keeps_the_ordered_pair_and_drops_co_persistence_and_noise():
    """known answer: 0 -> 1 at lag 2 is kept; the co-persistent pair 2 <-> 3 (same lift both ways) and the borderline noise pair 0 -> 7 are not."""
    from stsae.measure.lag_lift import ordered_pairs

    rows = high_lift_pairs(_chunks(_ordered_fixture()), 12, taus=[1, 2, 3])
    keep = {(r["i"], r["j"], r["tau"]) for r in ordered_pairs(rows, _chunks(_ordered_fixture()))}
    assert (0, 1, 2) in keep
    assert not {(2, 3, 1), (3, 2, 1), (2, 3, 2), (3, 2, 2), (0, 7, 2)} & keep
    both_ways = [r for r in rows if (r["i"], r["j"], r["tau"]) == (2, 3, 1)][0]
    assert abs(both_ways["lift"] - both_ways["lift_ji"]) / both_ways["lift"] < 0.05      # the null alone cannot tell it from order


def test_null_expected_count_is_symmetric_so_the_sign_test_uses_one_half():
    rows = high_lift_pairs(_chunks(_ordered_fixture()), 12, taus=[1])
    by = {(r["i"], r["j"]): r for r in rows}
    for (i, j), r in by.items():
        if (j, i) in by:
            assert r["expected"] == pytest.approx(by[(j, i)]["expected"])


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ordered_pairs_finds_nothing_in_order_free_data(seed):
    """must fail: windows with no order at all (the persistence fixture without the 0 -> 1 rule) give no ordered pairs."""
    from stsae.measure.lag_lift import ordered_pairs

    rng = np.random.default_rng(seed)
    c = rng.random((400, 64, 12)) < 0.03
    for b in range(400):
        if rng.random() < 0.3:
            s = rng.integers(0, 54)
            c[b, s : s + 10, 2] = True
            c[b, s : s + 10, 3] = True
    rows = high_lift_pairs(_chunks(c), 12, taus=[1, 2, 3])
    assert ordered_pairs(rows, _chunks(c)) == []


def test_ordered_pairs_needs_the_symmetric_screen():
    """must fail: rows without q_sym (not from high_lift_pairs) are never selected."""
    from stsae.measure.lag_lift import ordered_pairs

    assert ordered_pairs([{"i": 0, "j": 1, "tau": 1, "lift": 9.0, "lift_ji": 1.0, "n_cooccur": 50, "n_rev": 2, "expected": 1.0, "z": 9.0, "q": 0.0}], lambda: iter([])) == []


def _run_windows(directions, run=10, shift=5, B=200, L=64, M=12, seed=0, rate=0.03):
    """Background noise windows, plus len(directions) windows holding a 10-token run of feature 0 and one of feature 1 shifted by ``shift`` = 5.
    Direction +1 puts 1 after 0 (n_01(5) = 10, n_10(5) = 0), direction -1 puts 0 after 1 (the reverse): each window is strongly ordered, the direction is per window."""
    c = np.random.default_rng(seed).random((B, L, M)) < rate
    c[:, :, :2] = False
    for w, d in enumerate(directions):
        s = 10
        a, b = (0, 1) if d > 0 else (1, 0)
        c[w, s : s + run, a] = True
        c[w, s + shift : s + shift + run, b] = True
    return c


def test_window_direction_known_answer():
    """hand counts: i on at {0, 1, 2}, j on at {1, 2, 3}, lag 1.  n_ij = 3 (t = 0, 1, 2), n_ji = 1 (t = 1)."""
    from stsae.measure.lag_lift import window_direction

    c = np.zeros((2, 8, 2), dtype=bool)
    c[:, [0, 1, 2], 0] = True
    c[:, [1, 2, 3], 1] = True
    f, r = window_direction(lambda: iter([c[:1], c[1:]]), 1, np.array([0, 1]), np.array([1, 0]))
    assert f.tolist() == [[3, 1], [3, 1]] and r.tolist() == [[1, 3], [1, 3]]


def test_ordered_pairs_sign_test_is_over_windows_known_p():
    """six windows that all say 0 -> 1: n_ij = 18, n_ji = 6, and the exact sign test gives p = (1/2)^6, not the pooled binomial's much smaller value."""
    from stsae.measure.lag_lift import ordered_pairs

    c = np.zeros((6, 20, 2), dtype=bool)
    c[:, [0, 1, 2], 0] = True
    c[:, [1, 2, 3], 1] = True
    row = {"i": 0, "j": 1, "tau": 1, "lift": 9.0, "lift_ji": 1.0, "n_cooccur": 18, "n_rev": 6, "expected": 1.0, "z": 9.0, "q": 0.0, "q_sym": 0.0}
    out = ordered_pairs([row], lambda: iter([c]))
    assert [(r["n_windows"], r["n_windows_ij"]) for r in out] == [(6, 6)]
    assert out[0]["p_dir"] == pytest.approx(1 / 64)
    four = {**row, "n_cooccur": 12, "n_rev": 4}
    assert ordered_pairs([four], lambda: iter([c[:4]])) == []                       # 4 informative windows < min_windows = 5
    assert ordered_pairs([four], lambda: iter([c[:4]]), min_windows=4)[0]["p_dir"] == pytest.approx(1 / 16)


def test_ordered_pairs_refuses_batches_that_do_not_match_the_rows():
    """must fail: per-window counts that do not add up to the pooled ones mean the wrong ``batches``."""
    from stsae.measure.lag_lift import ordered_pairs

    c = np.zeros((6, 20, 2), dtype=bool)
    c[:, [0, 1, 2], 0] = True
    c[:, [1, 2, 3], 1] = True
    row = {"i": 0, "j": 1, "tau": 1, "lift": 9.0, "lift_ji": 1.0, "n_cooccur": 17, "n_rev": 6, "expected": 1.0, "z": 9.0, "q": 0.0, "q_sym": 0.0}
    with pytest.raises(ValueError, match="do not add up"):
        ordered_pairs([row], lambda: iter([c]))


def test_ordered_pairs_rejects_a_pair_whose_direction_flips_between_windows():
    """must fail (the clustered-pairs case): 6 windows say 0 -> 1 and 3 say 1 -> 0, 10 against 0 each.  Pooled that is 60 against 30: the old token-pair
    binomial gave p ~ 0.001 with a lift ratio of 2 and selected the pair.  Per window it is 6 of 9, p = 0.25, and the pair is not selected."""
    from scipy.stats import binom

    from stsae.measure.lag_lift import ordered_pairs

    c = _run_windows([+1] * 6 + [-1] * 3)
    rows = high_lift_pairs(_chunks(c), 12, taus=[5])
    r = [x for x in rows if (x["i"], x["j"]) == (0, 1)][0]
    assert (r["n_cooccur"], r["n_rev"]) == (60, 30) and r["q_sym"] <= 0.1 and r["lift"] >= 2 * r["lift_ji"]
    assert binom.sf(r["n_cooccur"] - 1, r["n_cooccur"] + r["n_rev"], 0.5) < 0.01       # vacuous unless the pooled test would fire
    assert (0, 1, 5) not in {(x["i"], x["j"], x["tau"]) for x in ordered_pairs(rows, _chunks(c))}


def test_ordered_pairs_keeps_runs_when_every_window_agrees():
    """known answer for the same builder: eight windows that all say 0 -> 1 give p = (1/2)^8 and are kept."""
    from stsae.measure.lag_lift import ordered_pairs

    c = _run_windows([+1] * 8)
    rows = high_lift_pairs(_chunks(c), 12, taus=[5])
    out = [x for x in ordered_pairs(rows, _chunks(c)) if (x["i"], x["j"], x["tau"]) == (0, 1, 5)]
    assert len(out) == 1 and out[0]["p_dir"] == pytest.approx(1 / 256) and (out[0]["n_windows"], out[0]["n_windows_ij"]) == (8, 8)
