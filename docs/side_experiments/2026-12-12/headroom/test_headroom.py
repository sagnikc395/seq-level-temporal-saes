"""Known-answer and must-fail tests for headroom.py v2 (HEADROOM_RULE_v2.md).  Run: pytest -q test_headroom.py"""
import torch, pytest
import headroom as H

# B was 64 at first and failed from overfitting (about 1k fit rows against 84 features at penalty 1e-6, held-out dFVE -0.03); raised to 1024, tolerances unchanged.
D, L, B = 12, 48, 1024
POS = torch.arange(14, L - 3)            # s-6 >= 8 and s+3 <= L-1 always exist; s-4 >= 10 for the shuffle controls


def iid(seed=0):
    return torch.randn(B, L, D, generator=torch.Generator().manual_seed(seed))


def ar1(phi, seed=0):
    g = torch.Generator().manual_seed(seed); x = torch.zeros(B, L + 60, D); e = torch.randn(B, L + 60, D, generator=g)
    for t in range(1, L + 60):
        x[:, t] = phi * x[:, t - 1] + (1 - phi ** 2) ** 0.5 * e[:, t]
    return x[:, 60:]


def mat(seed, gain=0.8):
    return torch.randn(D, D, generator=torch.Generator().manual_seed(seed + 100)) * gain / D ** 0.5


def shifted(x, A, shift, noise=0.1, seed=5):
    """r_s = A x_{s+shift} + noise for s in 3..L-4; zero elsewhere."""
    r = torch.zeros_like(x)
    r[:, 3:L - 3] = torch.einsum("de,ble->bld", A, x[:, 3 + shift:L - 3 + shift]) + noise * torch.randn(B, L - 6, D, generator=torch.Generator().manual_seed(seed))
    return r


def run(x, r, lam=1e-6, seed=1, n=32):
    gen = torch.Generator().manual_seed(seed); accs = H.make_accs(D)
    for i in range(0, B // 2, n):                                   # fit on the first half of the windows
        H.update(accs, x[i:i + n], r[i:i + n], POS, gen)
    fits = H.fit(accs, lam, D)
    return H.summarize([H.shard_sums(x[i:i + n], r[i:i + n], POS, fits, gen) for i in range(B // 2, B, n)])   # score on the other half


def planted(A):
    return float((A @ A.T).trace()) / D                              # E||A x||^2 / E||x||^2 for unit-variance iid x


def test_known_answer_lag1_is_recovered_by_past3_and_nothing_else_is():
    x = iid(); A = mat(1); s = run(x, shifted(x, A, -1))
    assert s["Qp"] == pytest.approx(planted(A), rel=0.10)                     # past3 beats 3 random earlier positions by the planted share
    assert abs(s["null_other_only3"]) < 0.02 * planted(A)                     # null: the same offsets from another window explain nothing
    assert abs(s["explained"]["future3"]) < 0.02 * planted(A)                 # the future carries nothing
    assert s["mse"]["base"] == pytest.approx(s["mse_intercept"], rel=0.05)    # the base variant must not recover a lag-1 plant


def test_must_fail_future_dependence_is_not_seen_by_past_only_variants():
    x = iid(); A = mat(2); s = run(x, shifted(x, A, +1))
    assert abs(s["Qp"]) < 0.01 * planted(A) and abs(s["explained"]["past3"]) < 0.02 * planted(A)    # off-by-one guard
    assert s["explained"]["future3"] == pytest.approx(planted(A), rel=0.10)                           # while future3 does see it


def test_must_fail_dependence_on_current_position_only_is_not_credited_to_the_past():
    x = iid(); A = mat(3); s = run(x, shifted(x, A, 0))                        # r_s = A x_s: the part x_s explains must not show up in Qp
    assert abs(s["Qp"]) < 0.02 * planted(A)
    assert s["x_s_alone_recovers"] == pytest.approx(planted(A), rel=0.10)      # ... and the base variant does recover it


def test_autocorrelated_x_gives_past3_the_predictable_part_of_x_s():
    phi = 0.8; x = ar1(phi); A = mat(4); s = run(x, shifted(x, A, 0))          # r_s = A x_s, x_s predictable from x_{s-1}
    truth = phi ** 2 * planted(A)                                              # Markov: x_{s-1} carries all of it
    assert 0.85 * truth < s["Qp"] < 1.05 * truth                              # shuffle_only (far past) takes a small share


def test_ridge_matches_lstsq_when_penalty_is_tiny():
    g = torch.Generator().manual_seed(3)
    X = torch.randn(500, 6, generator=g); R = X @ torch.randn(6, 4, generator=g) + 2.0 + 0.01 * torch.randn(500, 4, generator=g)
    acc = H.Acc(6, 4); acc.add(X, R)
    W, b = acc.ridge(1e-10)
    A = torch.cat([X, torch.ones(500, 1)], 1); sol = torch.linalg.lstsq(A, R).solution
    assert torch.allclose(W, sol[:6], atol=1e-3) and torch.allclose(b, sol[6], atol=1e-3)


def test_shuffle_controls_never_look_at_s_minus_3_or_later():
    x = torch.arange(L, dtype=torch.float32).view(1, L, 1).expand(B, L, 1)    # x_s = s, so a value reveals which position it came from
    s = POS.float().view(1, -1)
    f = H.shuffle_past(x, POS, torch.Generator().manual_seed(0)).view(B, len(POS), 4)
    assert bool((f[..., 1:] <= s.unsqueeze(-1) - 4).all()) and bool((f[..., 1:] >= 0).all())
    g = H.shuffle_past(x, POS, torch.Generator().manual_seed(0), k=6, with_x=False, reach=6).view(B, len(POS), 6)
    assert g.shape[-1] == 6 and bool((g <= s.unsqueeze(-1) - 7).all()) and bool((g >= 0).all())      # past6 covers s-1..s-6, so its control starts at s-7; no x_s column
    assert bool((g == s.unsqueeze(-1) - 7).any())                                                      # and it does reach the boundary (the bound is tight)


def test_other_window_donor_is_never_the_same_or_a_neighbouring_window():
    x = torch.arange(B, dtype=torch.float32).view(B, 1, 1).expand(B, L, 1)     # x = window index
    for seed in range(20):
        f = H.other_window(x, POS, torch.Generator().manual_seed(seed), with_x=False).view(B, len(POS), 3)
        donor = f[:, 0, 0]; me = torch.arange(B).float()
        gap = (donor - me).abs(); gap = torch.minimum(gap, B - gap)             # cyclic distance
        assert bool((gap >= 2).all())
