"""Temporal headroom (HEADROOM_SPEC.md): how much of a frozen SAE's residual is linearly predictable from neighbouring positions.

Pure tensor functions; the SAE encode/decode and shard reading live in the COOK driver.  x, r: [B, L, d] (x the scaled activation, r = x - x_hat).
Positions s run over `pos` (the repo's G minus its last 3 positions).  Variants are ridge regressions of r_s on blocks of x at s+o:
  base = {0}, causal = {0,-1,-2,-3}, noncausal = {0,1,2,3}; plus two controls built from other positions (past-only window shuffle, other window).
Pass 1 accumulates Gram matrices (fit/select shards); pass 2 scores held-out shards directly (exact SSE per shard) for the bootstrap.
shortcut: linear readout only, upgrade to a small MLP if the outcome is ambiguous."""
from __future__ import annotations
import torch

OFFS = (-3, -2, -1, 0, 1, 2, 3)
VARIANTS = {"base": (0,), "causal": (0, -1, -2, -3), "noncausal": (0, 1, 2, 3)}
CONTROLS = ("shuffle_past", "other_window")


def blocks(x: torch.Tensor, pos: torch.Tensor, offs=OFFS) -> torch.Tensor:
    """[B, L, d] -> [B*|pos|, d*len(offs)]: x_{s+o} for o in offs, concatenated in that order."""
    return torch.cat([x[:, pos + o] for o in offs], dim=-1).flatten(0, 1)


def target(r: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    return r[:, pos].flatten(0, 1)


def shuffle_past(x: torch.Tensor, pos: torch.Tensor, gen: torch.Generator, k: int = 3) -> torch.Tensor:
    """[x_s, k positions drawn uniformly from the same window at s-4 or earlier] -> [B*|pos|, d*(1+k)]."""
    B = x.shape[0]; out = [x[:, pos]]
    for _ in range(k):
        u = (torch.rand(B, len(pos), generator=gen, device=x.device) * (pos - 3)).long()          # uniform in [0, s-4]; gen lives on x's device
        out.append(torch.gather(x, 1, u.unsqueeze(-1).expand(-1, -1, x.shape[-1])))
    return torch.cat(out, dim=-1).flatten(0, 1)


def other_window(x: torch.Tensor, pos: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """[x_s, x_{s-1}, x_{s-2}, x_{s-3} taken from a different window of the same batch] -> [B*|pos|, 4d]."""
    B = x.shape[0]
    assert B >= 4, "other_window needs at least 4 windows in a batch"
    # shift in [2, B-2]: never the same window, and never a neighbour (in a packed shard a neighbour can be the same document)
    perm = (torch.arange(B, device=x.device) + torch.randint(2, B - 1, (1,), generator=gen, device=x.device)) % B
    return torch.cat([x[:, pos]] + [x[perm][:, pos - j] for j in (1, 2, 3)], dim=-1).flatten(0, 1)


class Acc:
    """Running Gram / cross-product of X [n, din] against R [n, dout], float64 sums of float32 products."""

    def __init__(self, din: int, dout: int, device: str = "cpu"):
        self.dev = device
        self.G = torch.zeros(din, din, dtype=torch.float64, device=device); self.C = torch.zeros(din, dout, dtype=torch.float64, device=device)
        self.sx = torch.zeros(din, dtype=torch.float64, device=device); self.sr = torch.zeros(dout, dtype=torch.float64, device=device); self.n = 0

    def add(self, X: torch.Tensor, R: torch.Tensor, chunk: int = 8192) -> None:
        for i in range(0, len(X), chunk):
            x, r = X[i:i + chunk].float().to(self.dev), R[i:i + chunk].float().to(self.dev)
            self.G += (x.T @ x).double(); self.C += (x.T @ r).double()
            self.sx += x.double().sum(0); self.sr += r.double().sum(0); self.n += len(x)

    def ridge(self, lam_rel: float, sel: torch.Tensor | None = None):
        """Centered ridge (intercept free).  lam = lam_rel * trace(Gc)/dim.  Returns W [din_sel, dout], b [dout]."""
        sel = torch.arange(self.G.shape[0]) if sel is None else sel.cpu()
        Gf, Cf, sxf, sr = self.G.cpu(), self.C.cpu(), self.sx.cpu(), self.sr.cpu()     # the solve is done on the CPU in float64
        G, C, sx = Gf[sel][:, sel], Cf[sel], sxf[sel]
        Gc = G - torch.outer(sx, sx) / self.n; Cc = C - torch.outer(sx, sr) / self.n
        lam = lam_rel * float(torch.trace(Gc)) / Gc.shape[0]
        W = torch.linalg.solve(Gc + lam * torch.eye(len(sel), dtype=torch.float64), Cc)
        b = sr / self.n - (sx / self.n) @ W
        return W.float(), b.float()


def sse(X: torch.Tensor, R: torch.Tensor, W: torch.Tensor, b: torch.Tensor, chunk: int = 8192) -> float:
    """Sum of squared error of the linear prediction, computed directly."""
    tot = 0.0
    for i in range(0, len(X), chunk):
        e = R[i:i + chunk].float() - (X[i:i + chunk].float() @ W.to(X.device) + b.to(X.device))
        tot += float(e.double().pow(2).sum())
    return tot


def sel_idx(offs_used, d: int) -> torch.Tensor:
    """Column indices of the blocks for the offsets in `offs_used`, in the layout of `blocks(..., OFFS)`."""
    return torch.cat([torch.arange(OFFS.index(o) * d, (OFFS.index(o) + 1) * d) for o in offs_used])


def shard_sums(x: torch.Tensor, r: torch.Tensor, pos: torch.Tensor, fits: dict, gen: torch.Generator) -> dict:
    """Pass 2 on one test shard.  `fits` maps variant -> (W, b) fitted in pass 1.  Returns the sums needed for the bootstrap."""
    X7, R = blocks(x, pos), target(r, pos); X = x[:, pos].flatten(0, 1)
    out = {"n": len(R), "sx": X.double().sum(0), "sx2": float(X.double().pow(2).sum()), "sr2": float(R.double().pow(2).sum())}
    for name, offs in VARIANTS.items():
        W, b = fits[name]; out[name] = sse(X7[:, sel_idx(offs, x.shape[-1])], R, W, b)
    for name, fn in (("shuffle_past", shuffle_past), ("other_window", other_window)):
        W, b = fits[name]; out[name] = sse(fn(x, pos, gen), R, W, b)
    return out


def summarize(shards: list[dict]) -> dict:
    """Totals over shards -> FVE-unit quantities.  Var_x pooled about the mean over the rows (eval.core.fve's definition)."""
    n = sum(s["n"] for s in shards); sx = sum(s["sx"] for s in shards); sx2 = sum(s["sx2"] for s in shards)
    var_x = sx2 / n - float((sx / n).pow(2).sum())
    mse = {k: sum(s[k] for s in shards) / n for k in (*VARIANTS, *CONTROLS)}
    d = {k: (mse["base"] - mse[k]) / var_x for k in mse if k != "base"}
    return {"var_x": var_x, "fve_sae": 1 - sum(s["sr2"] for s in shards) / n / var_x, "mse": mse, "dFVE": d,
            "Q": d["causal"] - d["shuffle_past"], "n": n}


def bootstrap_Q(shards: list[dict], n_boot: int = 1000, seed: int = 0) -> list[float]:
    """95% interval of Q by resampling shards (not rows)."""
    g = torch.Generator().manual_seed(seed); k = len(shards)
    qs = [summarize([shards[i] for i in torch.randint(0, k, (k,), generator=g)])["Q"] for _ in range(n_boot)]
    return [float(torch.quantile(torch.tensor(qs), 0.025)), float(torch.quantile(torch.tensor(qs), 0.975))]
