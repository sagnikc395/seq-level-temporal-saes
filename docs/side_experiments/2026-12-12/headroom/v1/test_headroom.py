"""Known-answer and must-fail tests for headroom.py (HEADROOM_SPEC.md section 4).  Run: pytest -q test_headroom.py"""
import torch, pytest
import headroom as H

# B was 64 at first and failed from overfitting (about 1k fit rows against 84 features at penalty 1e-6, held-out dFVE -0.03); raised to 1024, tolerances unchanged.
D, L, B = 12, 48, 1024
POS = torch.arange(14, L - 3)            # G' analogue: s-3 and s+3 always exist; s-4 >= 10 for the shuffle control


def synth(shift, seed=0, gain=0.8, noise=0.1):
    """x iid N(0,1); r_s = A x_{s+shift} + noise, with A a fixed random matrix.  Returns x, r and the planted explained share."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, L, D, generator=g)
    A = torch.randn(D, D, generator=g) * gain / D ** 0.5
    r = torch.zeros_like(x); r[:, 3:L - 3] = torch.einsum("de,ble->bld", A, x[:, 3 + shift:L - 3 + shift]) + noise * torch.randn(B, L - 6, D, generator=g)
    planted = float((A @ A.T).trace()) / D                         # E||A x||^2 / E||x||^2 with x iid unit variance
    return x, r, planted


def fit_and_score(x, r, lam=1e-6, seed=1):
    gen = torch.Generator().manual_seed(seed)
    accs = {"x7": H.Acc(7 * D, D), "shuffle_past": H.Acc(4 * D, D), "other_window": H.Acc(4 * D, D)}
    for i in range(0, B // 2, 32):                                  # fit on the first half of the windows
        xb, rb = x[i:i + 32], r[i:i + 32]
        accs["x7"].add(H.blocks(xb, POS), H.target(rb, POS))
        accs["shuffle_past"].add(H.shuffle_past(xb, POS, gen), H.target(rb, POS))
        accs["other_window"].add(H.other_window(xb, POS, gen), H.target(rb, POS))
    fits = {k: accs["x7"].ridge(lam, H.sel_idx(o, D)) for k, o in H.VARIANTS.items()}
    fits["shuffle_past"] = accs["shuffle_past"].ridge(lam); fits["other_window"] = accs["other_window"].ridge(lam)
    shards = [H.shard_sums(x[i:i + 32], r[i:i + 32], POS, fits, gen) for i in range(B // 2, B, 32)]   # score on the other half
    return H.summarize(shards), shards


def test_known_answer_lag1_is_recovered_and_nothing_else_is():
    x, r, planted = synth(shift=-1)
    s, _ = fit_and_score(x, r)
    assert s["dFVE"]["causal"] == pytest.approx(planted, rel=0.10)          # recovered within 10%
    assert abs(s["dFVE"]["noncausal"]) < 0.01 * planted                      # future positions carry nothing
    assert abs(s["dFVE"]["other_window"]) < 0.02 * planted                   # null: same offsets from another window
    assert abs(s["dFVE"]["shuffle_past"]) < 0.02 * planted                   # null: random earlier positions
    assert s["Q"] == pytest.approx(planted, rel=0.10)
    var_r = (1 - s["fve_sae"]) * s["var_x"]                                    # spec gate: the base variant must not recover a lag-1 plant
    assert s["mse"]["base"] == pytest.approx(var_r, rel=0.05)


def test_must_fail_future_dependence_is_not_seen_by_the_causal_variant():
    x, r, planted = synth(shift=+1)
    s, _ = fit_and_score(x, r)
    assert abs(s["dFVE"]["causal"]) < 0.01 * planted                         # off-by-one guard: causal must not see x_{s+1}
    assert s["dFVE"]["noncausal"] == pytest.approx(planted, rel=0.10)        # ... while the non-causal variant does
    assert abs(s["Q"]) < 0.01 * planted


def test_ridge_matches_lstsq_when_penalty_is_tiny():
    g = torch.Generator().manual_seed(3)
    X = torch.randn(500, 6, generator=g); R = X @ torch.randn(6, 4, generator=g) + 2.0 + 0.01 * torch.randn(500, 4, generator=g)
    acc = H.Acc(6, 4); acc.add(X, R)
    W, b = acc.ridge(1e-10)
    A = torch.cat([X, torch.ones(500, 1)], 1); sol = torch.linalg.lstsq(A, R).solution
    assert torch.allclose(W, sol[:6], atol=1e-3) and torch.allclose(b, sol[6], atol=1e-3)


def test_shuffle_past_never_looks_at_s_minus_3_or_later():
    x = torch.arange(L, dtype=torch.float32).view(1, L, 1).expand(B, L, 1)    # x_s = s, so a value reveals which position it came from
    f = H.shuffle_past(x, POS, torch.Generator().manual_seed(0)).view(B, len(POS), 4)
    s = POS.float().view(1, -1)
    assert bool((f[..., 1:] <= s.unsqueeze(-1) - 4).all()) and bool((f[..., 1:] >= 0).all())


def test_other_window_donor_is_never_the_same_or_a_neighbouring_window():
    x = torch.arange(B, dtype=torch.float32).view(B, 1, 1).expand(B, L, 1)     # x = window index
    for seed in range(20):
        f = H.other_window(x, POS, torch.Generator().manual_seed(seed)).view(B, len(POS), 4)
        donor = f[:, 0, 1]; me = torch.arange(B).float()
        gap = (donor - me).abs(); gap = torch.minimum(gap, B - gap)                 # cyclic distance
        assert bool((gap >= 2).all())
