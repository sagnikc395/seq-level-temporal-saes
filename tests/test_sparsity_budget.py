"""The write-budget gate (#27, PLAN.md 3.3): overlap must not buy capacity.

Writes at position s are ``n_s = sum_m sum_{tau<K} 1[z_{s-tau}^(m) != 0]``, so a
K-wide dictionary at k traces per position writes ~K*k times per position.  The
budget is k_bar = 20/K, and the gate is the *measured* mean over G, not the
arithmetic.
"""

from __future__ import annotations

import json

import pytest
import torch

from stsae.data.activations import TensorLoader
from stsae.eval.core import evaluate
from stsae.models import ConvSAE, ConvSAEConfig
from stsae.models.sparsity import check_write_budget, measured_writes, write_counts
from stsae.positions import burn_in_mask
from stsae.train.config import load_config

B_BURN_IN = 14


def _hand_built_codes() -> torch.Tensor:
    """One atom firing at every third position; z = 0 everywhere else."""
    z = torch.zeros(1, 1, 30)
    z[0, 0, ::3] = 1.0
    return z


def test_known_answer_hand_built_codes():
    """A hand-computed write pattern, over G only."""
    z = _hand_built_codes()
    # K=3: every output position s >= 2 is covered by exactly one of the three
    # taps, so n_s == 1 everywhere in G.
    mean, values = measured_writes(z, kernel_width=3, k_max=8)
    assert values.numel() == 30 - B_BURN_IN
    assert mean == pytest.approx(1.0)

    # K=1: n_s is just the firing indicator, and G = {14..29} holds 6 firings
    # (15, 18, 21, 24, 27) plus s=14 is not a multiple of 3 -> 5 of 16.
    mean_k1, values_k1 = measured_writes(z, kernel_width=1, k_max=8)
    fired_in_g = int(z[0, 0, B_BURN_IN:].sum())
    assert mean_k1 == pytest.approx(fired_in_g / values_k1.numel())

    # The restriction to G is what makes this different from effective_l0: the
    # burn-in positions see a truncated history.
    counts = write_counts(z, kernel_width=3)[0]
    assert counts[0] == 1 and counts[1] == 1  # s=0 fires, s=1 is covered by tau=1
    torch.testing.assert_close(counts[torch.as_tensor(burn_in_mask(30))], values)


def _on_the_fixture(tiny_acts, kernel_width: int, k: int):
    """A ConvSAE whose threshold was set on the same (scaled) distribution the
    eval loader serves, so the train-time and eval-time paths are comparable."""
    sae = ConvSAE(ConvSAEConfig(d_model=tiny_acts.shape[-1], n_atoms=256,
                                kernel_width=kernel_width, k=k)).train()
    x = next(iter(TensorLoader(tiny_acts, batch_size=8, seed=3))).float()
    return sae, sae(x, compute_aux=False)


def test_known_answer_k4_kbar5_on_the_fixture(tiny_acts):
    """K=4, k_bar=5 lands inside 20 +/- 10% on real activations."""
    sae, out = _on_the_fixture(tiny_acts, kernel_width=4, k=5)
    measured = out.metrics["measured_writes_mean"]
    assert abs(measured - 20.0) <= 2.0, measured
    check_write_budget(measured, target=20.0, tol=0.1)

    # And the same number comes back through the eval path it is reported from.
    m = evaluate(sae, TensorLoader(tiny_acts, batch_size=4, seed=3), n_batches=2,
                 write_target=20.0)
    assert abs(m["measured_writes_mean"] - 20.0) <= 2.0, m["measured_writes_mean"]


def test_fractional_kbar_is_what_keeps_K8_on_budget(tiny_acts):
    """k_bar = 20/8 = 2.5 lands on budget; round(20/8) = 2 is 20% under it.

    This is why ``k: matched`` resolves to the exact ratio: BatchTopK pools the
    selection over the batch, so 2.5 traces per position is meaningful.
    """
    _, out = _on_the_fixture(tiny_acts, kernel_width=8, k=2.5)
    check_write_budget(out.metrics["measured_writes_mean"], target=20.0, tol=0.1)

    _, rounded = _on_the_fixture(tiny_acts, kernel_width=8, k=2)
    with pytest.raises(ValueError, match="write budget violated"):
        check_write_budget(rounded.metrics["measured_writes_mean"], target=20.0, tol=0.1)


def test_must_fail_k20_at_k4_is_four_times_the_budget(tiny_acts):
    """k=20 at K=4 writes ~80 times per position; the check must reject it."""
    sae, out = _on_the_fixture(tiny_acts, kernel_width=4, k=20)
    measured = out.metrics["measured_writes_mean"]
    assert measured > 22.0, measured
    with pytest.raises(ValueError, match=f"{measured:.4f}"):
        check_write_budget(measured, target=20.0, tol=0.1)

    with pytest.raises(ValueError, match="write budget violated"):
        evaluate(sae, TensorLoader(tiny_acts, batch_size=4, seed=3), n_batches=2,
                 write_target=20.0)


def test_must_fail_training_aborts_and_names_the_value(tiny_acts, tmp_path):
    """The check is a hard failure in the training entry point, not a warning."""
    from stsae.train.loop import train

    acts_path = tmp_path / "acts.pt"
    torch.save(tiny_acts, acts_path)
    cfg = load_config(
        "configs/base.yaml",
        overrides=[
            "arm=conv", "device=cpu", "model.kernel_width=4", "model.n_atoms=64", "model.k=20",
            "train.max_steps=5", "train.batch_size=4", "train.log_every=5", "train.ckpt_every=5",
            "wandb.enabled=false",
        ],
    )
    cfg["data"] = {"kind": "tensor", "path": str(acts_path), "batch_size": 4}
    with pytest.raises(ValueError, match=r"measured mean n_s = \d+\.\d+"):
        train(cfg, results_root=tmp_path / "results")
    assert not (tmp_path / "results" / "conv-K4-M64-k20-s0" / "metrics.json").exists()


def test_the_budget_is_recorded_in_metrics_json(tiny_acts, tmp_path):
    """`measured_writes_mean` sits next to trace_l0 / effective_l0 (schema B)."""
    from stsae.train.loop import train

    acts_path = tmp_path / "acts.pt"
    torch.save(tiny_acts, acts_path)
    cfg = load_config(
        "configs/base.yaml",
        overrides=[
            "arm=conv", "device=cpu", "model.kernel_width=4", "model.n_atoms=64", "model.k=5",
            "train.max_steps=5", "train.batch_size=4", "train.log_every=5", "train.ckpt_every=5",
            "wandb.enabled=false",
        ],
    )
    cfg["data"] = {"kind": "tensor", "path": str(acts_path), "batch_size": 4}
    out_dir = train(cfg, results_root=tmp_path / "results")
    metrics = json.loads((out_dir / "metrics.json").read_text())
    for key in ("trace_l0", "effective_l0", "measured_writes_mean"):
        assert key in metrics
    check_write_budget(metrics["measured_writes_mean"], target=20.0, tol=0.1)


def test_empty_G_is_an_error_not_a_silent_mean_over_everything():
    with pytest.raises(ValueError, match="G is empty"):
        measured_writes(torch.ones(1, 1, 10), kernel_width=2, k_max=8)


def test_only_the_pareto_block_may_leave_the_budget():
    """Every enforced grid row claims the budget by arithmetic; the k-sweep,
    which is off-budget by design, says so in the config (#27)."""
    import yaml

    from stsae.train.config import expand_grid

    n_rows = len(expand_grid(yaml.safe_load(open("configs/grid.yaml"))))
    opted_out = []
    for i in range(n_rows):
        cfg = load_config("configs/base.yaml", "configs/grid.yaml", i)
        k, kw = cfg["model"]["k"], cfg["model"]["kernel_width"]
        if cfg["accounting"].get("enforce_write_budget", True):
            assert abs(k * kw - 20) <= 0.5, f"row {i}: k*K = {k * kw}, not the 20 budget"
        else:
            opted_out.append(cfg.get("_block"))
    assert set(opted_out) == {"conv_pareto"}, opted_out
