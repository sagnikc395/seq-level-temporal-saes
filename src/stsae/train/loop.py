"""Training loop: resume-by-default, checkpointed, preemption-tolerant.

`gpu-preempt` will kill a 150M-token run at least once, so resume is the
default path and not an opt-in flag (PLAN.md 4.2).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

from ..data.activations import build_loader
from ..eval.motifs import energy_profile, log_onset, motif_fractions
from ..models import build_model
from ..models.sparsity import check_write_budget
from ..positions import g_region, index_to_position
from .config import run_id as make_run_id


@dataclass
class TrainState:
    step: int = 0
    tokens: int = 0


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def cosine_lr(step: int, total: int, base_lr: float, warmup_frac: float = 0.05) -> float:
    warmup = max(1, int(warmup_frac * total))
    if step < warmup:
        return base_lr * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def checkpoint_step(path: Path) -> int:
    return int(path.stem.removeprefix("step_"))


def checkpoints(ckpt_dir: Path) -> list[Path]:
    return sorted(ckpt_dir.glob("step_*.pt"), key=checkpoint_step)


def latest_checkpoint(ckpt_dir: Path) -> Path | None:
    ckpts = checkpoints(ckpt_dir)
    return ckpts[-1] if ckpts else None


def save_dictionary(model, out_dir: Path, cfg: dict) -> None:
    """Write the frozen schema B's `make_tables.py` reads (PLAN.md 6.1)."""
    kernels = model.kernels()  # [M, K, d]
    W_enc = model.W_enc.detach()
    tensors = {
        "W_enc": (W_enc if W_enc.ndim == 3 else W_enc[:, :, None]).contiguous().cpu(),  # [M, d, K]
        "W_dec": kernels.cpu(),  # [M, K, d]
        "b_enc": model.b_enc.detach().cpu(),
        "b_dec": model.b_dec.detach().cpu(),
        "threshold": model.threshold.detach().cpu(),
    }
    meta = {"seed": str(cfg.get("seed", 0)), "git_sha": git_sha(), "arm": str(cfg.get("arm"))}
    if cfg.get("data", {}).get("layer") is not None:
        meta["layer"] = str(cfg["data"]["layer"])
    save_file(tensors, str(out_dir / "dictionary.safetensors"), metadata=meta)


def train(cfg: dict, results_root: str | Path, ckpt_root: str | Path | None = None, resume: bool = True) -> Path:
    torch.manual_seed(cfg.get("seed", 0))
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")

    rid = cfg.get("run_id") or make_run_id(cfg)
    out_dir = Path(results_root) / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(ckpt_root or out_dir / "ckpt")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    loader = build_loader(cfg, device=device, seed=cfg.get("seed", 0))
    model = build_model(cfg["arm"], d_model=loader.d_model, **cfg["model"]).to(device)
    model.normalize_decoder_()

    acct = cfg.get("accounting", {})
    k_max = int(acct.get("k_max", 8))
    write_target = float(acct.get("effective_l0_target", 20))
    write_tol = float(acct.get("write_tolerance", 0.1))
    enforce_writes = bool(acct.get("enforce_write_budget", True))

    tcfg = cfg["train"]
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], betas=(0.9, 0.999), eps=6.25e-10)

    window_len = cfg.get("window_len", 256)
    tokens_per_step = tcfg["batch_size"] * window_len
    total_steps = tcfg.get("max_steps") or tcfg["total_tokens"] // tokens_per_step

    state = TrainState()
    ckpt = latest_checkpoint(ckpt_dir) if resume else None
    if ckpt is not None:
        blob = torch.load(ckpt, map_location=device)
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        state = TrainState(**blob["state"])
        print(f"resumed from {ckpt} at step {state.step}", flush=True)

    run = _init_wandb(cfg, rid)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    model.train()
    log_every = tcfg.get("log_every", 100)
    ckpt_every = tcfg.get("ckpt_every", 2000)
    t0 = time.time()
    last = {}

    it = iter(loader)
    budget_checked = False
    seq_len = None
    while state.step < total_steps:
        x = next(it).float()
        seq_len = x.shape[1]
        lr = cosine_lr(state.step, total_steps, tcfg["lr"], tcfg.get("warmup_frac", 0.05))
        for g in opt.param_groups:
            g["lr"] = lr

        out = model(x)
        if not budget_checked and enforce_writes and "measured_writes_mean" in out.metrics:
            # Train start: n_s is a property of (K, k), so one batch settles it.
            # A misbudgeted run is not comparable to the baseline, so abort now
            # rather than after 150M tokens (PLAN.md 3.3).
            check_write_budget(out.metrics["measured_writes_mean"], write_target, write_tol,
                               context=f"{rid} train start")
            budget_checked = True
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        model.project_decoder_grad_()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("clip_grad", 1.0))
        opt.step()
        model.normalize_decoder_()

        state.step += 1
        state.tokens += tokens_per_step

        if state.step % log_every == 0 or state.step == total_steps:
            with torch.no_grad():
                # out.mse is already restricted to G, so the variance it is
                # compared against must be too (PLAN.md 3.3, #26).
                xg = x[:, g_region(x.shape[1], k_max)]
                var = (xg - xg.mean(dim=(0, 1), keepdim=True)).pow(2).sum(-1).mean()
                fve = float(1 - out.mse.detach() / var)
            last = {
                "step": state.step, "tokens": state.tokens, "lr": lr,
                "loss": float(out.loss.detach()), "mse": float(out.mse.detach()), "auxk": float(out.auxk.detach()),
                "fve": fve, "tok_per_s": state.tokens / max(time.time() - t0, 1e-9),
                **out.metrics,
            }
            print(json.dumps(last), flush=True)
            if run is not None:
                run.log(last, step=state.step)

        if state.step % ckpt_every == 0:
            _save_ckpt(ckpt_dir, model, opt, state, rid)

    _save_ckpt(ckpt_dir, model, opt, state, rid)
    save_dictionary(model, out_dir, cfg)
    # A requeue that resumes an already-finished run never enters the loop, so
    # take the position axis from a batch in that case.
    seq_len = seq_len if seq_len is not None else next(it).shape[1]
    region = g_region(seq_len, k_max)
    metrics = {**last, "step": state.step, "run_id": rid, "arm": cfg["arm"], "kernel_width": cfg["model"].get("kernel_width", 1),
               "n_atoms": cfg["model"]["n_atoms"], "k": cfg["model"]["k"], "seed": cfg.get("seed", 0),
               # The position set every number above was measured on (#26), in both
               # indices: s for the tensors, p = s + 1 for anything compared against
               # a Stage 1 span or a Stage 2 injection site (#25).
               "burn_in": region.start, "n_positions_G": len(range(seq_len)[region]),
               "first_position_G": index_to_position(region.start),
               "last_position_G": index_to_position(seq_len - 1),
               # x_s = c * h_{s+1}: the scale actually used, resolved from the cache
               # when the config leaves it null, so runs are comparable (#25).
               "scale_c": loader.x.scale, "drop_sink": loader.x.drop_sink,
               # The dataset and weights the numbers above were measured on, copied
               # from the cache's manifest: without them two runs' FVE are not
               # comparable and nothing says so (#45).
               **loader.provenance,
               "git_sha": git_sha(), "torch": torch.__version__}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if run is not None:
        run.finish()
    print(f"done -> {out_dir}", flush=True)
    return out_dir


def _save_ckpt(ckpt_dir: Path, model, opt, state: TrainState, run_id: str) -> None:
    first = not checkpoints(ckpt_dir)
    tmp = ckpt_dir / f"step_{state.step}.pt.tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": vars(state)}, tmp)
    tmp.rename(ckpt_dir / f"step_{state.step}.pt")
    # Keep the first checkpoint alongside the last two used for resume.
    for old in checkpoints(ckpt_dir)[1:-2]:
        old.unlink(missing_ok=True)
    if first:
        kernels = model.kernels()
        if kernels.shape[1] > 1:
            profile = energy_profile(kernels.float()).cpu()
            log_onset(run_id, state.step, kernels.shape[1], motif_fractions(profile)["motif_frac_onset"])


def _init_wandb(cfg: dict, rid: str):
    if not cfg.get("wandb", {}).get("enabled", False):
        return None
    try:
        import wandb
    except ImportError:
        return None
    os.environ.setdefault("WANDB_MODE", "offline")  # compute nodes have no outbound internet
    return wandb.init(project=cfg["wandb"].get("project", "stsae"), name=rid, config=cfg,
                      dir=cfg["wandb"].get("dir", "."), resume="allow", id=rid.replace("/", "_")[:63])
