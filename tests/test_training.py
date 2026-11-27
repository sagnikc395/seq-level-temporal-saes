"""Optimizer invariants, config resolution, and an end-to-end mini run."""

from __future__ import annotations

import json

import torch
import yaml

from stsae.data.activations import TensorLoader
from stsae.models import ConvSAE, ConvSAEConfig, build_model
from stsae.train.config import expand_grid, load_config, resolve_derived, run_id


def test_kernels_stay_unit_norm_after_a_step():
    sae = ConvSAE(ConvSAEConfig(d_model=12, n_atoms=16, kernel_width=4, k=3))
    sae.normalize_decoder_()
    opt = torch.optim.Adam(sae.parameters(), lr=1e-2)
    for _ in range(5):
        out = sae(torch.randn(3, 20, 12))  # > the burn-in B=14, or there is no loss (#26)
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        sae.project_decoder_grad_()
        opt.step()
        sae.normalize_decoder_()
        norms = sae.W_dec.flatten(1).norm(dim=1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)


def test_batch_topk_hits_the_target_l0():
    sae = ConvSAE(ConvSAEConfig(d_model=12, n_atoms=64, kernel_width=1, k=5)).train()
    out = sae(torch.randn(8, 32, 12), compute_aux=False)
    assert abs(out.metrics["trace_l0"] - 5.0) < 1e-6


def test_accounting_rules_resolve():
    cfg = resolve_derived(
        {"accounting": {"budget_atoms": 16384, "effective_l0_target": 20},
         "model": {"kernel_width": 4, "n_atoms": "param_matched", "k": "matched"}}
    )
    assert cfg["model"]["n_atoms"] == 4096
    assert cfg["model"]["k"] == 5


def test_grid_is_index_stable():
    rows = expand_grid(yaml.safe_load(open("configs/grid.yaml")))
    assert len(rows) >= 35
    assert rows[0]["arm"] == "batchtopk"
    # Indices are a contract with jobs already in the queue.
    assert rows[6]["arm"] == "conv"


def test_end_to_end_run_writes_valid_schema(tiny_acts, tmp_path):
    from stsae.train.loop import train

    acts_path = tmp_path / "acts.pt"
    torch.save(tiny_acts, acts_path)
    cfg = load_config(
        "configs/base.yaml",
        overrides=[
            # k must stay on the 20/K write budget or train() aborts (#27).
            "arm=conv", "device=cpu", "model.kernel_width=2", "model.n_atoms=64", "model.k=10",
            "train.max_steps=10", "train.batch_size=4", "train.log_every=5", "train.ckpt_every=5",
            "wandb.enabled=false", "data.kind=tensor", f"data.path={acts_path}",
            "data.batch_size=4", "data.shuffle_buffer=null", "data.root=null",
        ],
    )
    cfg["data"] = {"kind": "tensor", "path": str(acts_path), "batch_size": 4}
    out_dir = train(cfg, results_root=tmp_path / "results")

    assert (out_dir / "config.yaml").exists()
    assert (out_dir / "dictionary.safetensors").exists()
    metrics = json.loads((out_dir / "metrics.json").read_text())
    for key in ("fve", "trace_l0", "effective_l0", "measured_writes_mean", "frac_alive", "seed", "git_sha"):
        assert key in metrics
    assert out_dir.name == run_id(cfg)


def test_resume_picks_up_where_it_stopped(tiny_acts, tmp_path):
    from stsae.train.loop import latest_checkpoint, train

    acts_path = tmp_path / "acts.pt"
    torch.save(tiny_acts, acts_path)
    base = load_config("configs/base.yaml", overrides=["device=cpu", "wandb.enabled=false"])
    base["data"] = {"kind": "tensor", "path": str(acts_path), "batch_size": 4}
    base["model"].update(kernel_width=2, n_atoms=32, k=10)
    base["train"].update(max_steps=6, batch_size=4, ckpt_every=3, log_every=3)

    ckpt_dir = tmp_path / "ckpt"
    train(base, results_root=tmp_path / "r", ckpt_root=ckpt_dir)
    assert latest_checkpoint(ckpt_dir).stem == "step_6"

    base["train"]["max_steps"] = 9
    train(base, results_root=tmp_path / "r", ckpt_root=ckpt_dir)
    assert latest_checkpoint(ckpt_dir).stem == "step_9"


def test_build_model_ignores_foreign_keys():
    m = build_model("batchtopk", d_model=8, n_atoms=16, k=3, kernel_width=1, hi_frac=0.2)
    assert m.cfg.n_atoms == 16
