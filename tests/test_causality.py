"""The test that defines the architecture: a causal encoder cannot see the future."""

from __future__ import annotations

import pytest
import torch

from stsae.models import ConvSAE, ConvSAEConfig


@pytest.mark.parametrize("kw", [1, 2, 4, 8])
def test_future_perturbation_leaves_past_traces_bit_identical(kw):
    sae = ConvSAE(ConvSAEConfig(d_model=16, n_atoms=32, kernel_width=kw, k=4)).eval()
    x = torch.randn(2, 24, 16)
    t = 12

    pre_a = sae.encode_pre(x)
    x2 = x.clone()
    x2[:, t + 1 :] = torch.randn_like(x2[:, t + 1 :])
    pre_b = sae.encode_pre(x2)

    assert torch.equal(pre_a[:, :, : t + 1], pre_b[:, :, : t + 1])
    assert not torch.equal(pre_a[:, :, t + 1 :], pre_b[:, :, t + 1 :])


def test_noncausal_encoder_does_see_the_future():
    """Guards against the causal test passing for the wrong reason."""
    sae = ConvSAE(ConvSAEConfig(d_model=16, n_atoms=32, kernel_width=4, k=4, causal=False)).eval()
    x = torch.randn(2, 24, 16)
    pre_a = sae.encode_pre(x)
    x2 = x.clone()
    x2[:, 13:] = torch.randn_like(x2[:, 13:])
    assert not torch.equal(pre_a[:, :, :13], sae.encode_pre(x2)[:, :, :13])


@pytest.mark.parametrize("kw", [2, 4])
def test_decoder_is_causal(kw):
    """A trace at t may only write to outputs t .. t+K-1."""
    sae = ConvSAE(ConvSAEConfig(d_model=8, n_atoms=4, kernel_width=kw, k=1)).eval()
    acts = torch.zeros(1, 4, 20)
    acts[0, 2, 10] = 1.0
    y = sae.decode_nobias(acts)[0]  # [d, L]
    nonzero = (y.abs().sum(0) > 1e-6).nonzero().flatten().tolist()
    assert nonzero == list(range(10, 10 + kw))
