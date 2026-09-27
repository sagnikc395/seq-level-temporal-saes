"""The correctness gate (PLAN.md 1.3): a K=1 Conv-SAE IS a BatchTopK SAE.

Two independent implementations, same weights -> bit-comparable outputs.  If
this fails, every downstream number is meaningless.
"""

from __future__ import annotations

import torch

from stsae.models import BatchTopKSAE, BatchTopKSAEConfig, ConvSAE, ConvSAEConfig

D, M, K_SPARSE = 32, 64, 8


def _paired_models():
    dense = BatchTopKSAE(BatchTopKSAEConfig(d_model=D, n_atoms=M, k=K_SPARSE))
    conv = ConvSAE(ConvSAEConfig(d_model=D, n_atoms=M, kernel_width=1, k=K_SPARSE))
    with torch.no_grad():
        conv.W_enc.copy_(dense.W_enc[:, :, None])
        conv.W_dec.copy_(dense.W_dec[:, :, None])
        conv.b_enc.copy_(dense.b_enc)
        conv.b_dec.copy_(dense.b_dec)
    return dense, conv


def test_forward_is_identical():
    dense, conv = _paired_models()
    dense.eval(), conv.eval()
    x = torch.randn(4, 16, D)

    out_d, out_c = dense(x, compute_aux=False), conv(x, compute_aux=False)
    torch.testing.assert_close(out_d.pre_acts, out_c.pre_acts, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_d.acts, out_c.acts, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_d.x_hat, out_c.x_hat, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_d.mse, out_c.mse, atol=1e-6, rtol=1e-6)
    assert out_d.metrics["trace_l0"] == out_c.metrics["trace_l0"]
    assert out_d.metrics["effective_l0"] == out_c.metrics["effective_l0"]


def test_training_trajectories_match():
    """Same data, same init, same optimizer -> the same loss curve."""
    dense, conv = _paired_models()
    dense.train(), conv.train()
    opt_d = torch.optim.Adam(dense.parameters(), lr=1e-3)
    opt_c = torch.optim.Adam(conv.parameters(), lr=1e-3)

    g = torch.Generator().manual_seed(7)
    for _ in range(20):
        x = torch.randn(4, 16, D, generator=g)
        for model, opt in ((dense, opt_d), (conv, opt_c)):
            out = model(x)
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            model.project_decoder_grad_()
            opt.step()
            model.normalize_decoder_()
        torch.testing.assert_close(dense(x, compute_aux=False).mse, conv(x, compute_aux=False).mse,
                                   atol=1e-5, rtol=1e-4)

    torch.testing.assert_close(dense.W_dec, conv.W_dec[:, :, 0], atol=1e-5, rtol=1e-4)


def test_fve_within_noise_on_fixture(tiny_acts):
    """End-to-end form of the gate, on real activations."""
    from stsae.data.activations import TensorLoader
    from stsae.eval.core import evaluate

    dense, conv = _paired_models()
    d_model = tiny_acts.shape[-1]
    dense = BatchTopKSAE(BatchTopKSAEConfig(d_model=d_model, n_atoms=256, k=K_SPARSE))
    conv = ConvSAE(ConvSAEConfig(d_model=d_model, n_atoms=256, kernel_width=1, k=K_SPARSE))
    with torch.no_grad():
        conv.W_enc.copy_(dense.W_enc[:, :, None])
        conv.W_dec.copy_(dense.W_dec[:, :, None])
        conv.b_enc.copy_(dense.b_enc)
        conv.b_dec.copy_(dense.b_dec)

    loader = TensorLoader(tiny_acts, batch_size=4, seed=3)
    m_d = evaluate(dense, loader, n_batches=4)
    m_c = evaluate(ConvSAE.eval(conv), TensorLoader(tiny_acts, batch_size=4, seed=3), n_batches=4)
    assert abs(m_d["fve"] - m_c["fve"]) < 1e-4
    assert abs(m_d["effective_l0"] - m_c["effective_l0"]) < 1e-4
    assert abs(m_d["frac_alive"] - m_c["frac_alive"]) < 1e-6
