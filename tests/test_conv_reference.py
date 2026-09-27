"""Conv encoder/decoder against explicit double-loop references."""

from __future__ import annotations

import pytest
import torch

from stsae.models import ConvSAE, ConvSAEConfig
from stsae.models.sparsity import effective_l0


def _reference_decode(kernels: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:
    """x_hat[b, t, c] = sum_m sum_tau z[b, m, t-tau] * D[m, tau, c]."""
    m, kw, d = kernels.shape
    b, _, ell = acts.shape
    out = torch.zeros(b, ell, d)
    for t in range(ell):
        for tau in range(kw):
            if t - tau < 0:
                continue
            out[:, t] += acts[:, :, t - tau] @ kernels[:, tau, :]
    return out


@pytest.mark.parametrize("kw", [1, 2, 3, 5])
def test_decode_matches_reference(kw):
    sae = ConvSAE(ConvSAEConfig(d_model=6, n_atoms=7, kernel_width=kw, k=3))
    acts = torch.randn(2, 7, 11).relu()
    got = sae.decode_nobias(acts).transpose(1, 2)
    want = _reference_decode(sae.kernels(), acts)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kw", [1, 2, 4])
def test_encode_matches_reference(kw):
    """pre[b, m, t] = sum_tau <x[t-K+1+tau] - b_dec, W_enc[m, :, tau]> + b_enc[m]."""
    sae = ConvSAE(ConvSAEConfig(d_model=5, n_atoms=6, kernel_width=kw, k=2))
    with torch.no_grad():
        sae.b_dec.normal_()
        sae.b_enc.normal_()
    x = torch.randn(2, 9, 5)
    got = sae.encode_pre(x)

    xc = x - sae.b_dec
    want = torch.zeros_like(got)
    for t in range(x.shape[1]):
        for tau in range(kw):
            src = t - (kw - 1) + tau
            if src < 0:
                continue
            want[:, :, t] += xc[:, src] @ sae.W_enc[:, :, tau].T
    want += sae.b_enc[None, :, None]
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kw", [1, 2, 4])
def test_effective_l0_matches_brute_force(kw):
    acts = (torch.rand(3, 5, 12) > 0.8).float()
    b, m, ell = acts.shape
    total = 0
    for bi in range(b):
        for t in range(ell):
            for mi in range(m):
                for tau in range(kw):
                    if t - tau >= 0 and acts[bi, mi, t - tau] != 0:
                        total += 1
    expected = total / (b * ell)
    torch.testing.assert_close(effective_l0(acts, kw), torch.tensor(expected), atol=1e-5, rtol=1e-5)
