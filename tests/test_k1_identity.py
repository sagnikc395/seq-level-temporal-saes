"""The correctness gate (PLAN.md 1.3): a K=1 Conv-SAE IS a BatchTopK SAE.

Two independent implementations, same weights -> bit-comparable outputs.  If
this fails, every downstream number is meaningless.
"""

from __future__ import annotations

import json
import sys

import pytest
import torch
from safetensors.torch import save_file

from stsae.data.activations import FIXTURE_SCALE_C, CacheMeta, TensorLoader
from stsae.eval.core import load_run
from stsae.eval.k1_identity import check_k1_identity
from stsae.evaluate import main
from stsae.models import BatchTopKSAE, BatchTopKSAEConfig, ConvSAE, ConvSAEConfig
from stsae.positions import g_region
from stsae.train.loop import save_dictionary, train

D, M, K_SPARSE = 32, 64, 8


def _paired_models(d_model=D, n_atoms=M):
    dense = BatchTopKSAE(BatchTopKSAEConfig(d_model=d_model, n_atoms=n_atoms, k=K_SPARSE))
    conv = ConvSAE(ConvSAEConfig(d_model=d_model, n_atoms=n_atoms, kernel_width=1, k=K_SPARSE))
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


def test_codes_reconstructions_and_metrics_match_on_scaled_fixture(tiny_acts):
    dense, conv = _paired_models(d_model=tiny_acts.shape[-1], n_atoms=256)
    dense.threshold.fill_(0.5)
    conv.threshold.copy_(dense.threshold)
    loader = TensorLoader(tiny_acts, batch_size=4, seed=3)
    assert loader.scale == FIXTURE_SCALE_C
    check_k1_identity(dense, conv, loader, n_batches=4, compare_outputs=True)


def test_metrics_exclude_burn_in():
    dense, conv = _paired_models(d_model=1, n_atoms=2)
    with torch.no_grad():
        dense.W_enc[:, 0] = torch.tensor([1., -1.])
        dense.W_dec.copy_(dense.W_enc)
        conv.W_enc.copy_(dense.W_enc.unsqueeze(-1))
        conv.W_dec.copy_(dense.W_dec[:, :, None])
    x = -torch.ones(1, 16, 1)
    x[:, g_region(x.shape[1], dense.cfg.k_max), 0] = torch.tensor([0., 2.])
    scores = check_k1_identity(dense, conv, [x], n_batches=1, compare_outputs=True)
    expected = {"fve": 1.0, "trace_l0": 0.5, "effective_l0": 0.5, "frac_alive": 0.5}
    assert scores == {"batchtopk": expected, "conv": expected}


def test_cli_records_pass_and_rejects_perturbed_decoder(tiny_acts, tmp_path, monkeypatch, capsys):
    cache = tmp_path / "acts"
    cache.mkdir()
    windows = tiny_acts[:8].contiguous()
    n_windows, length, d_model = windows.shape
    CacheMeta("fixture", 8, length, d_model, n_windows, 1, scale=FIXTURE_SCALE_C).save(cache)
    save_file({"acts": windows}, str(cache / "shard_00000.safetensors"))
    arms = ("batchtopk", "conv")
    for arm in arms:
        train({"arm": arm, "run_id": arm, "device": "cpu", "window_len": length,
               "model": {"n_atoms": M, "k": K_SPARSE, "kernel_width": 1},
               "accounting": {"effective_l0_target": K_SPARSE},
               "data": {"root": str(cache), "batch_size": 4, "shuffle_buffer": 8},
               "train": {"lr": 3e-4, "batch_size": 4, "max_steps": 3}}, tmp_path)

    monkeypatch.setattr(sys, "argv", ["stsae.evaluate", "--k1-identity", "--results", str(tmp_path),
                                    "--acts", str(cache), "--runs", "conv", "batchtopk",
                                    "--n-batches", "2", "--batch-size", "4", "--device", "cpu"])
    main()
    assert "[ok] K=1 identity on G" in capsys.readouterr().out
    for arm in arms:
        assert json.loads((tmp_path / arm / "metrics.json").read_text())["k1_identity_passed"] is True

    meta = CacheMeta.load(cache)
    meta.scale *= 2
    meta.save(cache)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "expected scale_c=" in capsys.readouterr().err
    meta.scale = FIXTURE_SCALE_C
    meta.save(cache)

    conv, cfg = load_run(tmp_path / "conv")
    with torch.no_grad():
        conv.W_dec[0].mul_(10)
    save_dictionary(conv, tmp_path / "conv", cfg)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "K=1 identity failed on G: fve:" in capsys.readouterr().err
    for arm in arms:
        assert json.loads((tmp_path / arm / "metrics.json").read_text())["k1_identity_passed"] is False
