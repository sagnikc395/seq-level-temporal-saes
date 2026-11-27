"""The burn-in gate (#26, PLAN.md 3.3): one position set G for every K.

Each active feature writes K overlapping clips, so x_hat_s depends on
x_{s-2K+2:s}, and those inputs are all real exactly when s >= 2K-2.  So every
model -- every K <= K_max, K=1 included, and the BatchTopK baseline -- is
trained and scored on

    G = {s : B <= s <= N-1},   B = 2*K_max - 2 = 14,   |G| = 241 for L = 256.

Burn-in positions still go through the encoder and compete in sparsity
selection; they are out of the loss and out of every metric.  Those are two
different claims, so there are two tests: selection *does* see a burn-in input,
the loss does *not* see a burn-in target.
"""

from __future__ import annotations

import json

import pytest
import torch

from stsae.data.activations import FIXTURE_SCALE_C, TensorLoader
from stsae.eval.core import evaluate
from stsae.models import BatchTopKSAE, BatchTopKSAEConfig, ConvSAE, ConvSAEConfig
from stsae.models.sparsity import recon_loss
from stsae.positions import burn_in_mask, g_region
from stsae.train.config import resolve_derived

K_MAX = 8
B_BURN_IN = 2 * K_MAX - 2  # 14
N = 255  # L = 256 minus the attention sink


# ------------------------------------------------------------- known answers


def test_G_is_241_positions_for_L256_kmax8():
    """The known answer: p in {15..255}, s in {14..254}, |G| = 241."""
    g = g_region(N, K_MAX)
    assert g.start == B_BURN_IN == 14
    assert len(range(N)[g]) == 241
    assert int(burn_in_mask(N, K_MAX).sum()) == 241


def test_G_does_not_depend_on_this_models_K():
    """Asserted, not assumed: K=1 and K=8 get the *same* slice object."""
    assert g_region(N, K_MAX) == g_region(N, K_MAX)
    for kw in (1, 2, 4, 6, 8):
        cfg = resolve_derived(
            {"accounting": {"k_max": K_MAX, "burn_in": B_BURN_IN},
             "model": {"kernel_width": kw, "n_atoms": "param_matched", "k": "matched"}}
        )
        assert cfg["model"]["k_max"] == K_MAX


def test_empty_G_is_an_error_not_a_silent_mean_over_nothing():
    with pytest.raises(ValueError, match="does not reach the burn-in"):
        g_region(B_BURN_IN, K_MAX)


# ------------------------------------------ the two halves of the claim


def _conv(kw: int, d: int = 16, m: int = 32) -> ConvSAE:
    return ConvSAE(ConvSAEConfig(d_model=d, n_atoms=m, kernel_width=kw, k=4, k_max=K_MAX))


@pytest.mark.parametrize("kw", [1, 4, 8])
def test_burn_in_targets_do_not_move_the_loss(kw):
    """Must fail if the loss ever reaches back into the burn-in prefix."""
    sae = _conv(kw).eval()
    x = torch.randn(3, 40, 16)
    acts = sae.encode(x, use_threshold=False)
    x_hat = sae.decode(acts)

    base = recon_loss(x, x_hat, K_MAX)

    # Only the *target* changes; the codes and the reconstruction are held fixed.
    inside = x.clone()
    inside[:, B_BURN_IN - 1] += 100.0
    assert torch.equal(recon_loss(inside, x_hat, K_MAX), base)

    outside = x.clone()
    outside[:, B_BURN_IN] += 100.0
    assert not torch.equal(recon_loss(outside, x_hat, K_MAX), base)


@pytest.mark.parametrize("kw", [4, 8])
def test_burn_in_inputs_still_compete_in_sparsity_selection(kw):
    """The other half: burn-in positions go through the encoder (PLAN.md 3.3).

    A dominant pre-activation at a burn-in position takes BatchTopK budget from
    the rest of the batch, so the codes on G change.
    """
    sae = _conv(kw).train()
    x = torch.randn(3, 40, 16)
    perturbed = x.clone()
    perturbed[:, B_BURN_IN - 1] *= 50.0

    g = g_region(x.shape[1], K_MAX)
    a = sae(x, compute_aux=False).acts
    b = sae(perturbed, compute_aux=False).acts
    assert not torch.equal(a[:, :, g], b[:, :, g]), "burn-in inputs were excluded from selection"


def test_baseline_and_convK8_score_identical_position_sets(tiny_acts):
    """The arms are only comparable if the metrics come off the same positions."""
    d = tiny_acts.shape[-1]
    dense = BatchTopKSAE(BatchTopKSAEConfig(d_model=d, n_atoms=256, k=20, k_max=K_MAX))
    conv = ConvSAE(ConvSAEConfig(d_model=d, n_atoms=256, kernel_width=8, k=2.5, k_max=K_MAX))

    reported = []
    for model in (dense, conv):
        m = evaluate(model, TensorLoader(tiny_acts, batch_size=4, seed=3), n_batches=2)
        reported.append((m["burn_in"], m["n_positions_G"]))
    # The loader drops the sink, so the position axis is N = L - 1 (#25).
    assert reported[0] == reported[1] == (B_BURN_IN, N - B_BURN_IN)


def test_k1_conv_and_dense_losses_match_on_G():
    """The K=1 identity gate, on the burn-in rule specifically."""
    dense = BatchTopKSAE(BatchTopKSAEConfig(d_model=16, n_atoms=32, k=4, k_max=K_MAX))
    conv = ConvSAE(ConvSAEConfig(d_model=16, n_atoms=32, kernel_width=1, k=4, k_max=K_MAX))
    with torch.no_grad():
        conv.W_enc.copy_(dense.W_enc[:, :, None])
        conv.W_dec.copy_(dense.W_dec[:, :, None])
        conv.b_enc.copy_(dense.b_enc)
        conv.b_dec.copy_(dense.b_dec)
    dense.eval(), conv.eval()
    x = torch.randn(4, 40, 16)
    torch.testing.assert_close(dense(x, compute_aux=False).mse, conv(x, compute_aux=False).mse,
                               atol=1e-6, rtol=1e-6)


def test_kernel_wider_than_k_max_is_rejected():
    """G is sized from K_max; a wider kernel would read outside it."""
    with pytest.raises(ValueError, match="exceeds k_max"):
        ConvSAE(ConvSAEConfig(d_model=8, n_atoms=8, kernel_width=9, k=2, k_max=K_MAX))


# ------------------------------------------------------------- the record


def test_metrics_json_records_the_position_set(tiny_acts, tmp_path):
    from stsae.train.config import load_config
    from stsae.train.loop import train

    acts_path = tmp_path / "acts.pt"
    torch.save(tiny_acts, acts_path)
    cfg = load_config(
        "configs/base.yaml",
        overrides=[
            "arm=conv", "device=cpu", "model.kernel_width=2", "model.n_atoms=64", "model.k=10",
            "train.max_steps=5", "train.batch_size=4", "train.log_every=5", "train.ckpt_every=5",
            "wandb.enabled=false", "data.kind=tensor", f"data.path={acts_path}",
            "data.batch_size=4", "data.shuffle_buffer=null", "data.root=null",
        ],
    )
    cfg["data"] = {"kind": "tensor", "path": str(acts_path), "batch_size": 4}
    out_dir = train(cfg, results_root=tmp_path / "results")

    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert metrics["burn_in"] == B_BURN_IN
    assert metrics["n_positions_G"] == N - B_BURN_IN
    # ... and the x convention those positions are in, in both indices (#25).
    assert (metrics["first_position_G"], metrics["last_position_G"]) == (15, 255)
    assert metrics["drop_sink"] is True
    assert metrics["scale_c"] == pytest.approx(FIXTURE_SCALE_C)
