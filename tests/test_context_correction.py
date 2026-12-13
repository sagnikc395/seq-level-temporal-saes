"""#15 on planted data: each variant recovers what it is for, and nothing else.

Synthetic codes with a known coupling in the residual.  The real-run known answer (diagonal removes < 1% at lag 1 on a trained
BatchTopK SAE) needs that SAE and is not tested here.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import FIXTURE_RESULTS
import torch

from stsae.measure import context_correction as cc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import make_tables  # noqa: E402

M, D, L, K_MAX = 16, 32, 120, 2
FIRST = 2 * K_MAX - 2 + 8
PAIRS = [(0, 1), (2, 3), (4, 5)]
FAST = {"seeds": (0,), "batch": 64}


def _decoder():
    W = torch.randn(M, D, generator=torch.Generator().manual_seed(0))
    return W / W.norm(dim=1, keepdim=True)


def _codes(n_docs, seed, p=0.06):
    g = torch.Generator().manual_seed(seed)
    on = torch.rand(n_docs, L, M, generator=g) < p
    return on, 0.5 + torch.rand(n_docs, L, M, generator=g)


def _planted(kind, n_docs=40, seed=1):
    """kind "order": j fires one step after i and the residual at t is f_i(t-1) along j.
    kind "persist": atoms stay on, and the residual at t is f_j(t-1) along j."""
    W = _decoder()
    on, val = _codes(n_docs, seed)
    if kind == "order":
        for i, j in PAIRS:
            on[:, 1:, j] |= on[:, :-1, i]
        links = PAIRS
    else:
        for t in range(1, L):
            on[:, t] |= on[:, t - 1] & (torch.rand(n_docs, M, generator=torch.Generator().manual_seed(seed + t)) < 0.6)
        links = [(j, j) for _, j in PAIRS]
    f = on * val
    resid = 0.2 * torch.randn(n_docs, L, D, generator=torch.Generator().manual_seed(seed + 999))
    for i, j in links:
        resid[:, 1:] += f[:, :-1, i, None] * W[j]
    return cc.Split(f, resid), W


def _split(kind):
    full, W = _planted(kind, n_docs=60)
    return cc.Split(full.past[:40], full.resid[:40]), cc.Split(full.past[40:], full.resid[40:]), W


def _oracle(ev, W, links):
    """Error removed by the planted weights (all 1): the most any fit can honestly reach."""
    src, dst = torch.tensor([i for i, _ in links]), torch.tensor([j for _, j in links])
    base, ctx = cc.doc_sse(ev, W, src, dst, torch.ones(len(links)), 1, FIRST)
    return 1 - ctx.sum() / base.sum()


def test_known_answer_ordered_pairs_recover_a_coupling_the_diagonal_cannot():
    fit, ev, W = _split("order")
    picked = cc.select(fit, K_MAX, lags=(1,))[1]
    assert set(PAIRS) <= set(picked["ordered"])
    pairs = cc.correct_pairs(fit, ev, W, 1, FIRST, PAIRS, **FAST)
    diag = cc.correct_diagonal(fit, ev, W, 1, FIRST, picked["atoms"][: len(PAIRS)], **FAST)
    best = _oracle(ev, W, PAIRS)
    assert best > 0.08 and cc.error_removed(pairs)[0] > 0.95 * best and cc.error_removed(diag)[0] < 0.1 * best
    assert cc.compare(pairs, diag)[1] > 0.7 * best
    ctl = cc.correct_pairs(cc.shuffled_past(fit), cc.shuffled_past(ev, 1), W, 1, FIRST, PAIRS, **FAST)
    assert cc.error_removed(ctl)[0] < 0.02


def test_known_answer_the_diagonal_recovers_persistence_and_wrong_pairs_do_not():
    fit, ev, W = _split("persist")
    atoms = [j for _, j in PAIRS]
    diag = cc.correct_diagonal(fit, ev, W, 1, FIRST, atoms, **FAST)
    pairs = cc.correct_pairs(fit, ev, W, 1, FIRST, [(6, 7), (8, 9), (10, 11)], **FAST)
    best = _oracle(ev, W, [(j, j) for j in atoms])
    assert best > 0.08 and cc.error_removed(diag)[0] > 0.95 * best and cc.error_removed(pairs)[0] < 0.1 * best


def test_adamw_reaches_the_least_squares_weights():
    """The correction is linear in w, so a budget comparison is only fair if the fixed schedule gets to the solution."""
    fit, W = _planted("order")
    src, dst = torch.tensor([i for i, _ in PAIRS]), torch.tensor([j for _, j in PAIRS])
    w = cc.fit_correction(fit, W, src, dst, 1, FIRST, batch=64)
    f = fit.past[:, FIRST - 1 : L - 1][..., src].reshape(-1, len(src)).double()
    r = fit.resid[:, FIRST:].reshape(-1, D).double()
    gram = (W[dst] @ W[dst].T).double() * (f.T @ f)
    exact = torch.linalg.solve(gram, (f * (r @ W[dst].T.double())).sum(0))
    assert torch.allclose(w.double(), exact, atol=0.05), (w, exact)


def test_must_fail_unmatched_weight_budgets_are_refused():
    fit, ev, W = _split("order")
    two = cc.correct_pairs(fit, ev, W, 1, FIRST, PAIRS[:2], **FAST)
    three = cc.correct_diagonal(fit, ev, W, 1, FIRST, [1, 3, 5], **FAST)
    with pytest.raises(ValueError, match="unmatched weight budgets"):
        cc.compare(two, three)
    with pytest.raises(ValueError, match="diagonal weight"):
        cc.correct_pairs(fit, ev, W, 1, FIRST, [(1, 1)], **FAST)


def test_must_fail_slow_co_persistence_without_order_yields_no_pairs():
    """Two atoms on together for 10 tokens have high lift both ways.  Neither leads, so the pair variant must get no weights."""
    g = torch.Generator().manual_seed(3)
    blocks = torch.rand(40, L // 10, 3, generator=g) < 0.2
    on = (torch.rand(40, L, M, generator=g) < 0.06)
    for k, (i, j) in enumerate(PAIRS):
        on[..., i] = on[..., j] = blocks[..., k].repeat_interleave(10, dim=1)
    picked = cc.select(cc.Split(on.float(), torch.zeros(40, L, D)), K_MAX, lags=(1,))[1]
    assert set(PAIRS) <= set(picked["symmetric"]), "the synthetic is not producing co-persistence"
    assert not set(picked["ordered"]) & {(a, b) for i, j in PAIRS for a, b in ((i, j), (j, i))}


def test_must_fail_a_constant_offset_is_removed_but_is_not_memory():
    """The base residual has a non-zero mean and nothing depends on the past: error is removed, the past adds nothing over the control."""
    W = _decoder()
    on, val = _codes(60, 5, p=0.4)
    resid = 0.2 * torch.randn(60, L, D, generator=torch.Generator().manual_seed(7)) + 0.5 * W[3]
    fit, ev = cc.Split((on * val)[:40], resid[:40]), cc.Split((on * val)[40:], resid[40:])
    natural = cc.correct_diagonal(fit, ev, W, 1, FIRST, **FAST)
    control = cc.correct_diagonal(cc.shuffled_past(fit), cc.shuffled_past(ev, 1), W, 1, FIRST, **FAST)
    assert cc.error_removed(natural)[0] > 0.05 and abs(cc.compare(natural, control)[0]) < 0.01


def test_control_never_gives_a_document_its_own_past():
    past = torch.arange(9).float()[:, None, None]
    for seed in range(20):
        out = cc.shuffled_past(cc.Split(past, past), seed)
        assert not (out.past == past).any() and sorted(out.past.flatten().tolist()) == list(range(9))


def test_run_writes_every_row_matched_and_never_overwrites(tmp_path, monkeypatch):
    fit, ev, W = _split("order")
    rows = cc.run(fit, ev, W, K_MAX, lags=(1, 8), epochs=2, **FAST)
    by = {(r["variant"], r["lag"]): r for r in rows}
    for lag in (1, 8):
        assert by[("pairs", lag)]["n_weights"] == by[("diagonal_top", lag)]["n_weights"] == by[("random_pairs", lag)]["n_weights"]
        assert by[("diagonal+pairs", lag)]["n_weights"] == by[("diagonal+symmetric", lag)]["n_weights"] >= M
        assert by[("diagonal", lag)]["n_weights"] == M
    assert by[("pairs", 1)]["n_weights"] >= len(PAIRS)
    empty = [r for r in rows if r["n_weights"] == 0]
    assert all(np.isclose(r["error_removed"], 0) for r in empty)        # no ordered pairs is a result, not an error
    path = tmp_path / "stage1" / "context_correction.csv"
    path.parent.mkdir()
    path.write_text((FIXTURE_RESULTS / "stage1" / "context_correction.csv").read_text())
    cc.write_csv(rows, path, "run-a", 9, "abc")
    cc.write_csv(rows, path, "run-b", 9, "abc")
    back = make_tables.read_stage_csv(tmp_path, "stage1/context_correction.csv")       # the frozen schema accepts it
    assert [r["run_id"] for r in back] == ["run-a"] * len(rows) + ["run-b"] * len(rows)  # example rows gone, nothing lost
    with pytest.raises(ValueError, match="already holds"):
        cc.write_csv(rows, path, "run-a", 9, "abc")


def test_must_fail_a_run_that_does_not_record_its_depth_is_refused(monkeypatch):
    monkeypatch.setattr("sys.argv", ["cc", "--run", str(FIXTURE_RESULTS / "dummy-batchtopk-K1-M512-k20-s0"),
                                     "--acts", "unused", "--hs-index", "9", "--scale", "1", "--out", "unused", "--device", "cpu"])
    with pytest.raises(ValueError, match="no data.layer"):
        cc.main()


def test_must_fail_a_run_trained_at_another_depth_is_refused(monkeypatch):
    monkeypatch.setattr("stsae.eval.core.load_run", lambda run, device: (None, {"arm": "batchtopk", "data": {"layer": 8}}))
    monkeypatch.setattr("sys.argv", ["cc", "--run", "unused", "--acts", "unused", "--hs-index", "9", "--scale", "1", "--out", "unused",
                                     "--device", "cpu"])
    with pytest.raises(ValueError, match="trained at hidden_states"):
        cc.main()
