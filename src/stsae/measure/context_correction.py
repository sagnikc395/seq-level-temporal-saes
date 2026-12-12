"""Context correction, two variants at a matched weight count: the diagonal one (persistence) and the high-lift-pair one (ordered change) (PLAN.md 3.1, #15).

    x_hat_ctx(t) = x_hat_base(t) + sum_k w_k f_{src_k}(t - lag) W_dec[dst_k]          (arXiv 2607.17117)
    error removed = 1 - SSE_ctx / SSE_base, pooled over the evaluation documents

``src == dst`` is the published diagonal correction (persistence).  ``src != dst`` over ordered high-lift pairs is ours (ordered change).
One fit per lag, same optimiser for every variant.  Design, what follows the paper and what is our choice, and the points still
PROPOSED are in docs/stage1_evidence/context_correction_design.md.  Nothing here decides whether the replication held.

A raw error removed is not memory by itself: if the base residual has a non-zero mean, positive past codes can absorb it
whatever document they come from.  Read the "- shuffled past" rows.

Input is one document per row.  The training cache packs several documents into a window, where a lag could reach into another text,
so it is not used here.

shortcut: codes are held dense in memory ([300, 255, 16384] float32 is about 5 GB); store them sparse if the document count grows.
shortcut: no extraction step, the caller passes raw hidden states; write one when a real token-level SAE run exists.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from stsae.measure.lag_lift import MAX_TAU, MIN_MARGINAL, Q_FDR, expected_count, high_lift_pairs, lag_counts, ordered_pairs, window_cooccurrence
from stsae.positions import g_region

LAGS = (1, 2, 4, 8, 16, 32)                    # the paper's lags
PAIR_LAGS = tuple(t for t in LAGS if t <= MAX_TAU)   # lag_lift stops at MAX_TAU; 16 and 32 are diagonal only, for the decay
EPOCHS, LR, WEIGHT_DECAY = 10, 5e-3, 1e-3      # the paper's AdamW settings
BATCH, SEEDS, N_BOOT = 256, (0, 1), 2000       # ours: the paper does not state them
COLUMNS = ["variant", "lag", "n_weights", "error_removed", "ci_lo", "ci_hi"]


class Split(NamedTuple):
    past: torch.Tensor      # [N_docs, L, M] codes, read only at t - lag
    resid: torch.Tensor     # [N_docs, L, d] x - x_hat_base, read at t


@torch.no_grad()
def encode_docs(model, x: torch.Tensor, batch: int = 8) -> Split:
    """x [N_docs, L, d], already scaled -> codes and base residual, through the inference path (threshold, never batch top-k)."""
    codes, resid = [], []
    device = model.W_dec.device
    for part in x.split(batch):
        part = part.to(device, torch.float32)
        acts = model.encode(part, use_threshold=True)                 # [B, M, L]
        resid.append((part - model.decode(acts)).cpu())
        codes.append(acts.transpose(1, 2).cpu())
    return Split(torch.cat(codes), torch.cat(resid))


def _correction(f, W_dec, src, dst, w):
    return f.new_zeros(f.shape[0], W_dec.shape[0]).index_add_(1, dst, f[:, src] * w) @ W_dec


def _targets(split: Split, first: int) -> tuple[torch.Tensor, torch.Tensor]:
    n, L = split.resid.shape[:2]
    return torch.arange(n).repeat_interleave(L - first), torch.arange(first, L).repeat(n)


def fit_correction(split: Split, W_dec, src, dst, lag: int, first: int, seed: int = 0, *, epochs: int = EPOCHS, lr: float = LR,
                   batch: int = BATCH) -> torch.Tensor:
    """One weight per (src, dst), starting at zero (the base reconstruction), fitted with AdamW on targets t >= first."""
    if first - lag < 0:
        raise ValueError(f"first target {first} has no position {lag} before it")
    device = W_dec.device
    w = torch.zeros(len(src), device=device, requires_grad=True)
    if len(src) == 0:
        return w.detach()
    src, dst = src.to(device), dst.to(device)
    doc, pos = _targets(split, first)
    opt = torch.optim.AdamW([w], lr=lr, weight_decay=WEIGHT_DECAY)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(doc), generator=gen).split(batch):
            f = split.past[doc[idx], pos[idx] - lag].to(device)
            r = split.resid[doc[idx], pos[idx]].to(device)
            loss = (r - _correction(f, W_dec, src, dst, w)).pow(2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return w.detach()


@torch.no_grad()
def doc_sse(split: Split, W_dec, src, dst, w, lag: int, first: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-document (SSE_base, SSE_ctx) over targets t >= first."""
    device = W_dec.device
    src, dst = src.to(device), dst.to(device)
    base, ctx = [], []
    for doc in range(split.resid.shape[0]):
        r = split.resid[doc, first:].to(device)
        f = split.past[doc, first - lag : split.past.shape[1] - lag].to(device)
        base.append(float(r.pow(2).sum()))
        ctx.append(float((r - _correction(f, W_dec, src, dst, w)).pow(2).sum()))
    return np.array(base), np.array(ctx)


def correct(fit: Split, ev: Split, W_dec, src, dst, lag: int, first: int, seeds=SEEDS, **fit_kw) -> dict:
    """The one interface both variants go through.  SSE_ctx per evaluation document is averaged over the fit seeds."""
    src, dst = torch.as_tensor(src, dtype=torch.long), torch.as_tensor(dst, dtype=torch.long)
    if len(src) != len(dst):
        raise ValueError("src and dst must have one entry per weight")
    runs = [doc_sse(ev, W_dec, src, dst, fit_correction(fit, W_dec, src, dst, lag, first, s, **fit_kw), lag, first) for s in seeds]
    return {"n_weights": len(src), "sse_base": runs[0][0], "sse_ctx": np.mean([r[1] for r in runs], axis=0)}


def correct_diagonal(fit, ev, W_dec, lag, first, atoms=None, **kw) -> dict:
    atoms = torch.arange(W_dec.shape[0]) if atoms is None else torch.as_tensor(atoms, dtype=torch.long)
    return correct(fit, ev, W_dec, atoms, atoms, lag, first, **kw)


def correct_pairs(fit, ev, W_dec, lag, first, pairs, **kw) -> dict:
    if any(i == j for i, j in pairs):
        raise ValueError("a pair with i == j is a diagonal weight")
    return correct(fit, ev, W_dec, [i for i, _ in pairs], [j for _, j in pairs], lag, first, **kw)


def error_removed(res: dict, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """(point, 2.5%, 97.5%) of 1 - SSE_ctx / SSE_base, resampling documents."""
    base, ctx = res["sse_base"], res["sse_ctx"]
    idx = np.random.default_rng(seed).integers(0, len(base), (n_boot, len(base)))
    boot = 1 - ctx[idx].sum(1) / base[idx].sum(1)
    return float(1 - ctx.sum() / base.sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def compare(a: dict, b: dict, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """error removed by ``a`` minus ``b``, paired over documents.  Only for equal weight counts: otherwise the budget explains the gap."""
    if a["n_weights"] != b["n_weights"]:
        raise ValueError(f"unmatched weight budgets: {a['n_weights']} vs {b['n_weights']}")
    base = a["sse_base"]
    if not np.allclose(base, b["sse_base"]):
        raise ValueError("the two variants were scored on different residuals")
    diff = b["sse_ctx"] - a["sse_ctx"]
    idx = np.random.default_rng(seed).integers(0, len(base), (n_boot, len(base)))
    boot = diff[idx].sum(1) / base[idx].sum(1)
    return float(diff.sum() / base.sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def shuffled_past(split: Split, seed: int = 0) -> Split:
    """The paper's control: past codes from another document (same position, our choice).  No document keeps its own."""
    n = split.past.shape[0]
    if n < 2:
        raise ValueError("the control needs at least two documents")
    perm = np.random.default_rng(seed).permutation(n)
    donor = np.empty(n, dtype=np.int64)
    donor[perm] = np.roll(perm, 1)
    return Split(split.past[torch.from_numpy(donor)], split.resid)


def select(fit: Split, k_max: int, lags=PAIR_LAGS) -> dict:
    """Per lag, from the FIT documents only: ordered pairs (best first), the other pairs that pass the symmetric screen,
    and atoms ranked by how far their own lag co-firing exceeds the within-document shuffle."""
    M = fit.past.shape[-1]
    on = (fit.past[:, g_region(fit.past.shape[1], k_max)] > 0).numpy()
    batches = lambda: (on[i : i + 16] for i in range(0, len(on), 16))
    rows = high_lift_pairs(batches, M)                                   # its registered family: every lag up to MAX_TAU
    ordered = ordered_pairs(rows, batches)
    ctc, xtx, L = window_cooccurrence(batches, M)
    ctc_d, xtx_d = ctc.diagonal(), xtx.diagonal()
    out = {}
    for lag in lags:
        nij, ni, nj, _ = lag_counts(batches, M, lag)
        e = expected_count(ctc_d, xtx_d, L, lag)
        z = (nij.diagonal() - e) / np.sqrt(np.maximum(e, 1.0))
        eligible = np.flatnonzero((ni >= MIN_MARGINAL) & (nj >= MIN_MARGINAL))
        best = [(r["i"], r["j"]) for r in ordered if r["tau"] == lag]
        taken = set(best)
        out[lag] = {
            "ordered": best,
            "symmetric": [(r["i"], r["j"]) for r in rows if r["tau"] == lag and r["q_sym"] <= Q_FDR and (r["i"], r["j"]) not in taken],
            "atoms": eligible[np.argsort(-z[eligible], kind="stable")].tolist(),
        }
    return out


def _random_pairs(atoms: list, n: int, rng: np.random.Generator) -> list:
    if n > len(atoms) * (len(atoms) - 1):
        raise ValueError("not enough atoms for that many distinct pairs")
    out: set = set()
    while len(out) < n:
        i, j = rng.choice(len(atoms), 2, replace=False)
        out.add((atoms[i], atoms[j]))
    return sorted(out)


def run(fit: Split, ev: Split, W_dec, k_max: int = 8, lags=LAGS, seeds=SEEDS, seed: int = 0, **fit_kw) -> list[dict]:
    """All rows of results/stage1/context_correction.csv.  Every lag is scored on the same targets: t >= start of G + the largest lag."""
    first = g_region(fit.resid.shape[1], k_max).start + max(lags)
    if first >= fit.resid.shape[1]:
        raise ValueError(f"documents of {fit.resid.shape[1]} positions leave no target after position {first}")
    picked = select(fit, k_max, tuple(t for t in lags if t in PAIR_LAGS))
    fit_ctl, ev_ctl = shuffled_past(fit, seed), shuffled_past(ev, seed + 1)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    kw = {"seeds": seeds, **fit_kw}

    def add(name, lag, n, stats):
        rows.append(dict(zip(COLUMNS, [name, lag, n, *stats])))

    def both(name, fn, lag, *args):
        res = fn(fit, ev, W_dec, lag, first, *args, **kw)
        add(name, lag, res["n_weights"], error_removed(res))
        ctl = fn(fit_ctl, ev_ctl, W_dec, lag, first, *args, **kw)
        add(f"{name}, shuffled past", lag, ctl["n_weights"], error_removed(ctl))
        add(f"{name} - shuffled past", lag, res["n_weights"], compare(res, ctl))    # what the past adds beyond a constant offset
        return res

    for lag in lags:
        both("diagonal", correct_diagonal, lag)                                     # the replication
        if lag not in picked:
            continue
        p = picked[lag]
        n = min(len(p["ordered"]), len(p["atoms"]))                                 # matched: B weights each
        pairs = both("pairs", correct_pairs, lag, p["ordered"][:n])
        top = both("diagonal_top", correct_diagonal, lag, p["atoms"][:n])
        random = correct_pairs(fit, ev, W_dec, lag, first, _random_pairs(p["atoms"], n, rng), **kw)
        add("random_pairs", lag, n, error_removed(random))
        add("pairs - diagonal_top", lag, n, compare(pairs, top))
        add("pairs - random_pairs", lag, n, compare(pairs, random))

        m = min(len(p["ordered"]), len(p["symmetric"]))                             # incremental: full diagonal + m pairs each
        atoms = list(range(W_dec.shape[0]))
        others = [p["symmetric"][k] for k in rng.choice(len(p["symmetric"]), m, replace=False)] if m else []
        added = []
        for name, extra in (("diagonal+pairs", p["ordered"][:m]), ("diagonal+symmetric", others)):
            res = correct(fit, ev, W_dec, atoms + [i for i, _ in extra], atoms + [j for _, j in extra], lag, first, **kw)
            add(name, lag, res["n_weights"], error_removed(res))
            added.append(res)
        add("diagonal+pairs - diagonal+symmetric", lag, added[0]["n_weights"], compare(*added))
    return rows


def write_csv(rows: list[dict], path, run_id: str, hs_index: int, git_sha: str) -> None:
    """results/stage1/context_correction.csv (results/SCHEMA.md), one block of rows per SAE run.  The committed example rows are
    dropped; a run already in the file is refused, never overwritten."""
    path = Path(path)
    old: list[dict] = []
    if path.exists():
        with path.open(newline="") as fh:
            old = [r for r in csv.DictReader(fh) if r["git_sha"] != "example"]
        if any(r["run_id"] == run_id for r in old):
            raise ValueError(f"{path} already holds run {run_id}")
    new = [{"run_id": run_id, **r, "hs_index": hs_index, "git_sha": git_sha} for r in rows]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["run_id", *COLUMNS, "hs_index", "git_sha"], lineterminator="\n")
        w.writeheader()
        w.writerows(old + new)


def main() -> None:
    from stsae.data.activations import XConvention
    from stsae.eval.core import load_run
    from stsae.train.loop import git_sha

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="results/<run_id> of a token-level BatchTopK SAE")
    ap.add_argument("--acts", required=True, help="torch file [n_docs, 256, d]: raw hidden states, one document per row")
    ap.add_argument("--hs-index", required=True, type=int, help="the hidden_states index --acts was read at")
    ap.add_argument("--scale", required=True, type=float, help="the fixed scale c of the cache the SAE was trained on")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-fit", type=int, default=200)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    model, cfg = load_run(a.run, a.device)
    if cfg["arm"] != "batchtopk":
        raise ValueError(f"context correction is defined on a token-level SAE, not arm {cfg['arm']!r}")
    trained_at = cfg.get("data", {}).get("layer")
    if trained_at is None:
        raise ValueError(f"{a.run}/config.yaml has no data.layer: the depth the SAE was trained at cannot be checked")
    if int(trained_at) != a.hs_index:
        raise ValueError(f"SAE trained at hidden_states[{trained_at}], activations read at hidden_states[{a.hs_index}]")
    h = torch.load(a.acts, map_location="cpu")
    if h.shape[0] < a.n_fit + a.n_eval:
        raise ValueError(f"need {a.n_fit + a.n_eval} documents, got {h.shape[0]}")
    x = XConvention(a.scale, True, h.shape[-1], context=a.acts)(h.float())   # raises if the scale does not fit these activations
    fit, ev = encode_docs(model, x[: a.n_fit]), encode_docs(model, x[a.n_fit : a.n_fit + a.n_eval])
    k_max = model.cfg.k_max
    g = g_region(x.shape[1], k_max)
    err = ev.resid[:, g].pow(2).sum()
    xg = x[a.n_fit : a.n_fit + a.n_eval][:, g]
    print(f"fit docs {a.n_fit}, eval docs {a.n_eval}, positions {x.shape[1]}, hidden_states[{a.hs_index}], "
          f"FVU {float(err / (xg - xg.mean((0, 1))).pow(2).sum()):.4f}, L0 {float((ev.past[:, g] > 0).sum(-1).float().mean()):.2f}")
    write_csv(run(fit, ev, model.W_dec.detach(), k_max), a.out, Path(a.run).name, a.hs_index, git_sha())
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
