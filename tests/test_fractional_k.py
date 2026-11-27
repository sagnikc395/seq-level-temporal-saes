"""Fractional k in batch_topk (#16: K=8 at effective L0 20 needs k = 2.5).

known answer: k=2.5 over a [2, 16, 4] batch keeps exactly round(2.5*2*4) = 20 entries.
must fail: an integer k must behave exactly as before (k*B*L entries), so no existing run, gate or run id moves.
"""
import torch

from stsae.models.sparsity import batch_topk


def _pre(b: int = 2, m: int = 16, ell: int = 4) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.rand(b, m, ell, generator=g) + 0.1          # strictly positive and distinct, so ties cannot blur the count


def test_fractional_k_keeps_round_k_b_l_entries() -> None:
    out = batch_topk(_pre(), 2.5)
    assert int((out > 0).sum()) == 20


def test_integer_k_is_unchanged() -> None:
    for k in (1, 2, 3, 5):
        out = batch_topk(_pre(), k)
        assert int((out > 0).sum()) == k * 2 * 4
        assert torch.equal(out, batch_topk(_pre(), float(k))), "k and float(k) must agree exactly"
