"""Lag lift C_ij(tau) over a token-level BatchTopK SAE, tau <= 8, with a within-window shuffled null (PLAN.md 3.1, #14).

    C_ij(tau) = P(f_j(t+tau) > 0 | f_i(t) > 0) / P(f_j > 0)

Counted only on the evaluation positions G (the single ``positions.burn_in_mask``; codes come from the inference path
``encode(x, use_threshold=True)``, never the batch-wide training top-k) and only inside a window: t and t+tau are both in G
and in the same window.  Denominators match so that a feature firing everywhere has lift exactly 1: P(j|i) is over the t whose t+tau is in G,
and P(j) is over those t+tau positions.

Memory: one tau at a time, one sparse M x M count matrix whose size is the number of feature pairs seen at that lag (12 bytes each), never M x M x 8.
The null shuffles positions within each window, which keeps every feature's per-window count and destroys order.  Its mean has a closed form
(``expected_count``).  The p-value is the Poisson upper tail at that mean (pair counts are rare events, and a normal approximation is far too
optimistic at small means: it failed the no-order test); z = (n - E) / sqrt(max(E, 1)) is descriptive.  ``shuffled_null`` runs the shuffles themselves and is
used only by the test that checks the mean and the Poisson-like spread; it is not in the main path.
Eligibility is decided on the marginals the shuffle preserves (n_i over t and n_j over t+tau at least ``MIN_MARGINAL``), never on the observed pair count,
which would select an excess.  The BH family is every eligible ordered pair i != j at every lag in ``taus``; eligible pairs never seen together have p = 1.

Cost: 1 + len(taus) = 9 passes over the data at the defaults, and each pass needs codes, so cache the codes once rather than re-encoding;
no runtime has been measured.  The token budget and the first timing go in the PR before any real result is read.

Parameters below were fixed before any real run (there is no real 16k-atom run yet); changing them after one is an amendment.
Q_FDR = 0.10 is the level PREREGISTRATION.md section 7.3 sets for secondaries; its families do not include lag lift, so the family above is defined here.
The null does not separate order from co-persistence: two features that stay on together for 20 tokens have lift far above the null in both
directions (C_ij ~ C_ji).  ``lift_ji`` is reported beside every pair so that can be seen; whether to require asymmetry is the Stage 1 owner's call (#15).

shortcut: batches are densified per batch (bool [B, L, M] -> int32 sparse); upgrade: build the CSR from the active indices if B*L*M is too large.
shortcut: ``MIN_MARGINAL`` leaves rare features untested; upgrade: lower it when the 16k run has more tokens.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import scipy.sparse as sp
from scipy.stats import poisson

from stsae.positions import burn_in_mask

MAX_TAU, MIN_MARGINAL, R_NULL, Q_FDR = 8, 20, 20, 0.10
Batches = Callable[[], Iterable[np.ndarray]]               # re-callable: each call yields bool arrays [B, L_G, M]


def window_codes(model, x, k_max: int = 8) -> np.ndarray:
    """x [B, L, d] (already scaled) -> bool [B, L_G, M]: which atoms fire, on G only."""
    import torch

    if float(model.threshold) <= 0:
        raise ValueError("model.threshold <= 0: encode() would fall back to the batch-wide training top-k, which is not causal")
    with torch.no_grad():
        acts = model.encode(x, use_threshold=True)             # [B, M, L]
    keep = torch.from_numpy(burn_in_mask(acts.shape[-1], k_max))
    return (acts[..., keep] > 0).permute(0, 2, 1).cpu().numpy()


def permute_codes(codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Independent random order of the positions inside each window."""
    idx = rng.random(codes.shape[:2]).argsort(axis=1)
    return np.take_along_axis(codes, idx[:, :, None], axis=1)


def _csr(c: np.ndarray) -> sp.csr_matrix:
    return sp.csr_matrix(c.reshape(-1, c.shape[-1]).astype(np.int32))


def lag_counts(batches: Batches, M: int, tau: int) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, int]:
    """(n_ij, n_i, n_j, P): pair counts at lag tau, i-counts over t, j-counts over t+tau, and the number of (t, t+tau) position pairs."""
    nij, ni, nj, P = sp.csr_matrix((M, M), dtype=np.int64), np.zeros(M), np.zeros(M), 0
    for c in batches():
        L = c.shape[1]
        if L <= tau:
            raise ValueError(f"window of {L} positions has no lag {tau}")
        a, b = _csr(c[:, : L - tau]), _csr(c[:, tau:])
        nij = nij + (a.T @ b).astype(np.int64)
        ni += np.asarray(a.sum(0)).ravel()
        nj += np.asarray(b.sum(0)).ravel()
        P += a.shape[0]
    return nij.tocsr(), ni, nj, P


def window_cooccurrence(batches: Batches, M: int) -> tuple[sp.csr_matrix, sp.csr_matrix, int]:
    """(sum_w c_i^w c_j^w, sum over positions of 1[i and j both on], L_G): the two tau-independent terms of ``expected_count``."""
    ctc, xtx, L0 = sp.csr_matrix((M, M), dtype=np.int64), sp.csr_matrix((M, M), dtype=np.int64), None
    for c in batches():
        if L0 is None:
            L0 = c.shape[1]
        elif c.shape[1] != L0:
            raise ValueError("all windows must have the same number of positions")
        cw = sp.csr_matrix(c.sum(1).astype(np.int32))           # [B, M] per-window counts
        x = _csr(c)
        ctc = ctc + (cw.T @ cw).astype(np.int64)
        xtx = xtx + (x.T @ x).astype(np.int64)
    return ctc.tocsr(), xtx.tocsr(), int(L0)


def expected_count(ctc: float, xtx: float, L: int, tau: int) -> float:
    """E[n_ij(tau)] under a random order of the L positions in every window, i != j:  (L - tau) (sum_w c_i c_j - sum_w c_ij) / (L (L - 1))."""
    return (L - tau) * (ctc - xtx) / (L * (L - 1))


def lag_lift(batches: Batches, M: int, tau: int) -> dict:
    """Lift for every ordered pair (i != j) seen together at lag tau whose marginals pass MIN_MARGINAL; ``family`` is the number of eligible pairs."""
    nij, ni, nj, P = lag_counts(batches, M, tau)
    elig_i, elig_j = ni >= MIN_MARGINAL, nj >= MIN_MARGINAL
    coo = nij.tocoo()
    keep = (coo.row != coo.col) & elig_i[coo.row] & elig_j[coo.col] & (coo.data > 0)
    i, j, n = coo.row[keep], coo.col[keep], coo.data[keep].astype(float)
    lift = (n / ni[i]) / (nj[j] / P)
    rev = np.asarray(nij[j, i]).ravel()                         # n_ji(tau): the same pair the other way round
    with np.errstate(divide="ignore", invalid="ignore"):
        lift_ji = (rev / ni[j]) / (nj[i] / P)               # nan if the reverse feature never fires at a valid t
    family = int(elig_i.sum() * elig_j.sum() - (elig_i & elig_j).sum())      # ordered pairs i != j that could be tested
    return {"i": i, "j": j, "n": n, "lift": lift, "lift_ji": lift_ji, "n_pos": P, "family": family}


def shuffled_null(batches: Batches, M: int, tau: int, i: np.ndarray, j: np.ndarray, R: int = R_NULL, seed: int = 0) -> np.ndarray:
    """[R, n_pairs] counts n_ij(tau) of the candidate pairs under R within-window shuffles (same shuffle for every pair)."""
    out = np.zeros((R, len(i)))
    for r in range(R):
        rng = np.random.default_rng([seed, r, tau])
        nij, *_ = lag_counts(lambda: (permute_codes(c, rng) for c in batches()), M, tau)
        out[r] = np.asarray(nij[i, j]).ravel()
    return out


def bh_q(p: np.ndarray, m: int | None = None) -> np.ndarray:
    """Benjamini-Hochberg q-values for ``p``, in a family of ``m`` tests (default len(p)); the m - len(p) untested ones are taken to have p = 1."""
    n, m = len(p), (len(p) if m is None else m)
    if m < n:
        raise ValueError("family size smaller than the number of p-values")
    order = np.argsort(p)
    q = np.empty(n)
    ranked = p[order] * m / (np.arange(n) + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    return q


def high_lift_pairs(batches: Batches, M: int, taus: Iterable[int] = range(1, MAX_TAU + 1)) -> list[dict]:
    """One row per (i, j, tau) seen together: lift, lift_ji, n_cooccur, expected, z, q (BH over the whole eligible family of all lags), sorted by q then z."""
    ctc, xtx, L = window_cooccurrence(batches, M)
    rows: list[dict] = []
    family = 0
    for tau in taus:
        c = lag_lift(batches, M, tau)
        family += c["family"]
        if len(c["i"]) == 0:
            continue
        e = expected_count(np.asarray(ctc[c["i"], c["j"]]).ravel(), np.asarray(xtx[c["i"], c["j"]]).ravel(), L, tau)
        z = (c["n"] - e) / np.sqrt(np.maximum(e, 1.0))
        rows += [{"i": int(a), "j": int(b), "tau": tau, "lift": float(l), "lift_ji": float(lr), "n_cooccur": int(n), "expected": float(ee), "z": float(zz)}
                 for a, b, l, lr, n, ee, zz in zip(c["i"], c["j"], c["lift"], c["lift_ji"], c["n"], e, z)]
    if rows:
        q = bh_q(np.array([poisson.sf(r["n_cooccur"] - 1, max(r["expected"], 1e-12)) for r in rows]), family)
        for r, qq in zip(rows, q):
            r["q"] = float(qq)
    return sorted(rows, key=lambda r: (r["q"], -r["z"]))


def write_pairs(rows: list[dict], path) -> int:
    """results/stage1/lag_pairs.csv, the ticket's columns, only pairs with q <= Q_FDR; returns the row count."""
    import csv

    keep = [r for r in rows if r["q"] <= Q_FDR]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["i", "j", "tau", "lift", "n_cooccur", "z", "q"], extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(keep)
    return len(keep)
