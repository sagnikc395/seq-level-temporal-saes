"""The test that defines the architecture: a causal encoder cannot see the future."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import load_file, save_file

from stsae.eval.core import load_run
from stsae.models import ConvSAE, ConvSAEConfig, build_model
from stsae.train.loop import save_dictionary


@pytest.mark.parametrize("kw", [1, 2, 4, 8])
def test_future_perturbation_leaves_past_pre_activations_bit_identical(kw):
    sae = ConvSAE(ConvSAEConfig(d_model=16, n_atoms=32, kernel_width=kw, k=4)).eval()
    x = torch.randn(2, 24, 16)
    t = 12

    pre_a = sae.encode_pre(x)
    x2 = x.clone()
    x2[:, t + 1 :] = torch.randn_like(x2[:, t + 1 :])
    pre_b = sae.encode_pre(x2)

    assert torch.equal(pre_a[:, :, : t + 1], pre_b[:, :, : t + 1])
    assert not torch.equal(pre_a[:, :, t + 1 :], pre_b[:, :, t + 1 :])


@pytest.mark.parametrize("kw", [1, 2, 4, 8])
@pytest.mark.parametrize("use_threshold", [False, True], ids=["batchtopk", "threshold"])
def test_future_perturbation_leaves_current_code_bit_identical(kw, use_threshold):
    sae = ConvSAE(ConvSAEConfig(d_model=1, n_atoms=1, kernel_width=kw, k=0.5)).eval()
    with torch.no_grad():
        sae.W_enc.fill_(1)
        sae.threshold.fill_(kw + 0.5)
    t = 14
    x = torch.ones(1, 20, 1)
    x[:, t] = 4
    changed = x.clone()
    # This perturbation changes retained future codes while preserving the pooled cutoff.
    changed[:, t + 1] = 2

    before = sae.encode(x, use_threshold=use_threshold)
    after = sae.encode(changed, use_threshold=use_threshold)
    assert before[0, 0, t] == kw + 3
    assert torch.equal(before[:, :, : t + 1], after[:, :, : t + 1])
    assert not torch.equal(before[:, :, t + 1 :], after[:, :, t + 1 :])


def test_batchtopk_can_change_past_codes_when_future_changes_the_cutoff():
    sae = ConvSAE(ConvSAEConfig(d_model=1, n_atoms=1, kernel_width=1, k=0.05))
    with torch.no_grad():
        sae.W_enc.fill_(1)
        sae.threshold.fill_(1)
    t = 14
    x = torch.zeros(1, 20, 1)
    x[:, t] = 2
    changed = x.clone()
    changed[:, t + 1] = 3

    assert sae.encode(x, use_threshold=False)[0, 0, t] == 2
    assert sae.encode(changed, use_threshold=False)[0, 0, t] == 0
    assert sae.encode(x, use_threshold=True)[0, 0, t] == 2
    assert sae.encode(changed, use_threshold=True)[0, 0, t] == 2


def test_noncausal_encoder_does_see_the_future():
    """Guards against the causal test passing for the wrong reason."""
    sae = ConvSAE(ConvSAEConfig(d_model=1, n_atoms=1, kernel_width=4, k=1, causal=False)).eval()
    with torch.no_grad():
        sae.W_enc.fill_(1)
        sae.threshold.fill_(1)
    x = torch.zeros(1, 20, 1)
    x2 = x.clone()
    x2[:, 13] = 2
    assert not torch.equal(sae.encode_pre(x)[:, :, :13], sae.encode_pre(x2)[:, :, :13])
    assert not torch.equal(sae.encode(x)[:, :, :13], sae.encode(x2)[:, :, :13])


@pytest.mark.parametrize("arm", ["conv", "batchtopk", "tsae"])
@torch.no_grad()
def test_threshold_known_answers(arm):
    sae = build_model(arm, d_model=1, n_atoms=1, kernel_width=1, k=0.1).eval()
    sae.W_enc.fill_(1)
    x = torch.tensor([-1.0, 0.0, 1.0, 2.0, 3.0] * 4).view(1, 20, 1)
    expected = x.transpose(1, 2).relu()

    for threshold in (0.0, 2.0, 4.0):
        sae.threshold.fill_(threshold)
        codes = expected * (expected > threshold)
        assert torch.equal(sae.encode(x, use_threshold=True), codes)
        assert torch.equal(sae.encode(x), codes)
        assert torch.equal(sae(x).acts, codes)
        assert sae.threshold.item() == threshold


@torch.no_grad()
def test_load_run_requires_saved_threshold(tmp_path):
    (tmp_path / "config.yaml").write_text("arm: conv\nmodel: {n_atoms: 1, kernel_width: 1, k: 1}\n")
    sae = ConvSAE(ConvSAEConfig(d_model=1, n_atoms=1, kernel_width=1, k=1))
    sae.W_enc.fill_(1)
    sae(torch.full((1, 20, 1), 0.75))
    save_dictionary(sae, tmp_path, {"arm": "conv"})
    loaded, _ = load_run(tmp_path)
    assert loaded.threshold.item() == 0.75

    path = str(tmp_path / "dictionary.safetensors")
    tensors = load_file(path)
    del tensors["threshold"]
    save_file(tensors, path)
    with pytest.raises(ValueError, match=r"dictionary\.safetensors.*threshold"):
        load_run(tmp_path)


@pytest.mark.parametrize("kw", [2, 4])
def test_decoder_is_causal(kw):
    """A trace at t may only write to outputs t .. t+K-1."""
    sae = ConvSAE(ConvSAEConfig(d_model=8, n_atoms=4, kernel_width=kw, k=1)).eval()
    acts = torch.zeros(1, 4, 20)
    acts[0, 2, 10] = 1.0
    y = sae.decode_nobias(acts)[0]  # [d, L]
    nonzero = (y.abs().sum(0) > 1e-6).nonzero().flatten().tolist()
    assert nonzero == list(range(10, 10 + kw))
