"""Temporal headroom, design v2 (HEADROOM_RULE_v2.md): how much of a frozen SAE's residual is linearly predictable from EARLIER positions only.

v1 (kept in v1/) gave every variant the current position x_s, which removes the part of the error that is linear in x_s (39% at k=20, 73% at k=5) and made
Q answer the wrong question.  v2 variants never see x_s: a Conv decoder writes into s from codes computed at s-tau.

Pure tensor functions.  x, r: [B, L, d] (x the scaled activation, r = x - x_hat).  Positions s run over `pos` (G minus its last 3).
Variants are ridge regressions of r_s on blocks of x at s+o, o in OFFS = -6..+3.  Controls draw positions that carry no local information.
Pass 1 accumulates Gram matrices (fit/select shards); pass 2 scores held-out shards directly (exact SSE per shard) for the bootstrap.
shortcut: linear readout only, upgrade to a small MLP if the calibration check fails."""
from __future__ import annotations
import torch

OFFS = tuple(range(-6, 4))
VARIANTS = {"base": (0,), "causal": (0, -1, -2, -3), "noncausal": (0, 1, 2, 3),          # v1, with x_s, kept for the "recovered by x_s alone" number
            "past3": (-1, -2, -3), "past6": (-1, -2, -3, -4, -5, -6), "future3": (1, 2, 3)}   # v2, no x_s
CONTROL_BLOCKS = {"shuffle_past": 4, "other_window": 4, "shuffle_only3": 3, "shuffle_only6": 6, "other_only3": 3}   # number of d-blocks each control has
CONTROLS = tuple(CONTROL_BLOCKS)


def blocks(x: torch.Tensor, pos: torch.Tensor, offs=OFFS) -> torch.Tensor:
    """[B, L, d] -> [B*|pos|, d*len(offs)]: x_{s+o} for o in offs, concatenated in that order."""
    return torch.cat([x[:, pos + o] for o in offs], dim=-1).flatten(0, 1)


def target(r: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    return r[:, pos].flatten(0, 1)


def shuffle_past(x, pos, gen, k: int = 3, with_x: bool = True, reach: int = 3) -> torch.Tensor:
    """[x_s (if with_x), k positions drawn uniformly from the same window at s-(reach+1) or earlier] -> [B*|pos|, d*(k+with_x)].
    `reach` is the span of the variant the control is matched to (3 for past3, 6 for past6), so the control never overlaps it."""
    B = x.shape[0]; out = [x[:, pos]] if with_x else []
    for _ in range(k):
        u = (torch.rand(B, len(pos), generator=gen, device=x.device) * (pos - reach)).long()      # uniform in [0, s-reach-1]; gen lives on x's device
        out.append(torch.gather(x, 1, u.unsqueeze(-1).expand(-1, -1, x.shape[-1])))
    return torch.cat(out, dim=-1).flatten(0, 1)


def other_window(x, pos, gen, with_x: bool = True) -> torch.Tensor:
    """[x_s (if with_x), x_{s-1}, x_{s-2}, x_{s-3} taken from a different window of the same batch] -> [B*|pos|, d*(3+with_x)]."""
    B = x.shape[0]
    assert B >= 4, "other_window needs at least 4 windows in a batch"
    # shift in [2, B-2]: never the same window, and never a neighbour (callers also permute windows within a shard)
    perm = (torch.arange(B, device=x.device) + torch.randint(2, B - 1, (1,), generator=gen, device=x.device)) % B
    return torch.cat(([x[:, pos]] if with_x else []) + [x[perm][:, pos - j] for j in (1, 2, 3)], dim=-1).flatten(0, 1)


CONTROL_FNS = {"shuffle_past": lambda x, p, g: shuffle_past(x, p, g, 3, True), "other_window": lambda x, p, g: other_window(x, p, g, True),
               "shuffle_only3": lambda x, p, g: shuffle_past(x, p, g, 3, False), "shuffle_only6": lambda x, p, g: shuffle_past(x, p, g, 6, False, reach=6),
               "other_only3": lambda x, p, g: other_window(x, p, g, False)}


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

    def state(self) -> dict:
        return {"G": self.G.cpu(), "C": self.C.cpu(), "sx": self.sx.cpu(), "sr": self.sr.cpu(), "n": self.n}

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


def make_accs(d: int, device: str = "cpu") -> dict:
    accs = {"x": Acc(len(OFFS) * d, d, device)}
    accs.update({n: Acc(m * d, d, device) for n, m in CONTROL_BLOCKS.items()})
    return accs


def update(accs: dict, x, r, pos, gen) -> None:
    R = target(r, pos); accs["x"].add(blocks(x, pos), R)
    for n, f in CONTROL_FNS.items():
        accs[n].add(f(x, pos, gen), R)


def fit(accs: dict, lam_rel: float, d: int) -> dict:
    out = {k: accs["x"].ridge(lam_rel, sel_idx(o, d)) for k, o in VARIANTS.items()}
    out.update({n: accs[n].ridge(lam_rel) for n in CONTROLS})
    return out


def features(x, pos, gen) -> dict:
    X = blocks(x, pos); d = x.shape[-1]
    f = {k: X[:, sel_idx(o, d)] for k, o in VARIANTS.items()}
    f.update({n: fn(x, pos, gen) for n, fn in CONTROL_FNS.items()})
    return f


def shard_sums(x, r, pos, fits: dict, gen) -> dict:
    """Pass 2 on one test shard (or one batch of it).  `fits` maps name -> (W, b) fitted in pass 1.  Returns additive sums."""
    R = target(r, pos); X = x[:, pos].flatten(0, 1)
    out = {"n": len(R), "sx": X.double().sum(0), "sx2": float(X.double().pow(2).sum()), "sr": R.double().sum(0), "sr2": float(R.double().pow(2).sum())}
    for name, F in features(x, pos, gen).items():
        W, b = fits[name]; out[name] = sse(F, R, W, b)
    return out


def summarize(shards: list[dict]) -> dict:
    """Totals over shards -> FVE-unit quantities.  Var_x pooled about the mean over the rows (eval.core.fve's definition)."""
    n = sum(s["n"] for s in shards); sx = sum(s["sx"] for s in shards); sx2 = sum(s["sx2"] for s in shards); sr = sum(s["sr"] for s in shards)
    var_x = sx2 / n - float((sx / n).pow(2).sum())
    sr2 = sum(s["sr2"] for s in shards) / n
    names = (*VARIANTS, *CONTROLS)
    mse = {k: sum(s[k] for s in shards) / n for k in names}
    mse0 = sr2 - float((sr / n).pow(2).sum())                                   # intercept-only: no information at all
    gain = lambda k: (mse0 - mse[k]) / var_x                                    # explained beyond the mean residual, in FVE units
    return {"var_x": var_x, "fve_sae": 1 - sr2 / var_x, "mse": mse, "mse_intercept": mse0, "n": n,
            "explained": {k: gain(k) for k in names},
            "dFVE_vs_base": {k: (mse["base"] - mse[k]) / var_x for k in names if k != "base"},                # v1 quantities, for continuity
            "x_s_alone_recovers": gain("base"),
            "Qp": (mse["shuffle_only3"] - mse["past3"]) / var_x,                  # primary v2: 3 past positions vs 3 random earlier positions
            "Qp6": (mse["shuffle_only6"] - mse["past6"]) / var_x,
            "null_other_only3": gain("other_only3"),                              # harness gate: must be about 0
            "Q_v1": (mse["base"] - mse["causal"]) / var_x - (mse["base"] - mse["shuffle_past"]) / var_x}


def bootstrap(shards: list[dict], key: str = "Qp", n_boot: int = 1000, seed: int = 0) -> list[float]:
    """95% interval of summary[key] by resampling shards (not rows)."""
    g = torch.Generator().manual_seed(seed); k = len(shards)
    qs = torch.tensor([summarize([shards[i] for i in torch.randint(0, k, (k,), generator=g)])[key] for _ in range(n_boot)])
    return [float(torch.quantile(qs, 0.025)), float(torch.quantile(qs, 0.975))]
