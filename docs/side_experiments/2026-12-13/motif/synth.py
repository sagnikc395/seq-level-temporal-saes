"""Planted temporal structure: BatchTopK vs Conv K=4. See RULE.md. `python synth.py SEED` then `python synth.py read`."""
import json, sys, time

import numpy as np
import torch

from stsae.models.conv_sae import ConvSAE, ConvSAEConfig

DEV = "cuda" if torch.cuda.is_available() else "cpu"
L, T0, T1 = 64, 14, 61
ARMS = {"bt": (1, True), "conv4c": (4, True), "conv4n": (4, False)}
KS = {"den": [1, 2, 3, 5, 8, 12], "cpl5": [1, 2, 5, 8], "cpl10": [1, 2, 5, 8]}
SEEN = {"conv4c": [0, -1, -2, -3], "conv4n": [-1, 0, 1, 2]}  # positions the encoder at t sees
COVER = {"conv4c": [0, -1, -2, -3], "conv4n": [1, 0, -1, -2]}  # codes whose kernels write onto t
STEPS = 8000


def chains(n, m, rho, pi, g):
    u = torch.rand(n, L, m, generator=g)
    h = torch.zeros(n, L, m, dtype=torch.bool)
    h[:, 0] = u[:, 0] < pi
    for t in range(1, L):
        h[:, t] = torch.where(h[:, t - 1], u[:, t] >= (1 - pi) * (1 - rho), u[:, t] < pi * (1 - rho))
    return h


def world(task, seed, n_train, n_eval):
    g = torch.Generator().manual_seed(1000 + seed)
    n = n_train + n_eval
    if task == "den":
        F = torch.linalg.qr(torch.randn(40, 20, generator=g))[0].T
        h = chains(n, 20, 0.7, 0.5, g)
        a = h & (torch.rand(h.shape, generator=g) < 0.625)
        H = None
    else:
        parents = int(task[3:])
        F = torch.linalg.qr(torch.randn(256, 20, generator=g))[0].T
        C = torch.zeros(20, 10)
        for j in range(20):
            C[j, torch.randperm(10, generator=g)[:parents]] = 1
        h = chains(n, 10, 0.9, 0.05, g)
        a = ((h.float() @ C.T) > 0) & (torch.rand(n, L, 20, generator=g) < 0.5)
        H = torch.nn.functional.normalize(C.T @ F, dim=1)
    mag = (1 + 0.15 * torch.randn(a.shape, generator=g)).abs()
    x = (a * mag) @ F
    return {"train": x[:n_train], "x": x[n_train:], "s": h[n_train:].float(), "a": a[n_train:].float(), "F": F, "H": H}


def train(pool, K, causal, k, seed, steps, n_atoms=40):
    torch.manual_seed(seed)
    d = pool.shape[-1]
    m = ConvSAE(ConvSAEConfig(d_model=d, n_atoms=n_atoms, kernel_width=K, k=k, causal=causal, k_aux=d // 2,
                              dead_after_tokens=200_000)).to(DEV)
    with torch.no_grad():
        m.b_dec.copy_(pool[:256].mean((0, 1)))
    m.normalize_decoder_()
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = 3e-4 * min(1.0, (step + 1) / 1000)
        out = m(pool[torch.randint(len(pool), (16,), device=DEV)])
        opt.zero_grad()
        out.loss.backward()
        m.project_decoder_grad_()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        m.normalize_decoder_()
    m.eval()
    return m, float(out.mse.detach())


def at(z, offs, mean=False):
    """z [n, L, f]; codes at t+o for scored t, concatenated (or averaged) over offs."""
    parts = [z[:, T0 + o:T1 + o] for o in offs]
    return torch.stack(parts).mean(0) if mean else torch.cat(parts, -1)


def ridge(U, Y):
    """R2 (selection, test), mean over targets; split by sequence 60/20/20."""
    n = len(U)
    a, b = int(0.6 * n), int(0.8 * n)
    A, T = U[:a].reshape(-1, U.shape[-1]).double(), Y[:a].reshape(-1, Y.shape[-1]).double()
    mu, my = A.mean(0), T.mean(0)
    A, T = A - mu, T - my
    W = torch.linalg.solve(A.T @ A + torch.eye(A.shape[1], device=A.device, dtype=A.dtype), A.T @ T)
    out = []
    for part in (slice(a, b), slice(b, n)):
        P = (U[part].reshape(-1, U.shape[-1]).double() - mu) @ W + my
        y = Y[part].reshape(-1, Y.shape[-1]).double()
        out.append(float((1 - (y - P).pow(2).sum(0) / (y - y.mean(0)).pow(2).sum(0)).mean()))
    return out


def auc(cos):  # cos [n_true]
    taus = np.linspace(0, 1, 50)
    v = cos.cpu().numpy()
    return float(np.trapezoid([(v >= t).mean() for t in taus], taus))


def cosines(atoms, true):  # [M, d], [n, d] -> [n, M] absolute
    return (torch.nn.functional.normalize(true, dim=1) @ torch.nn.functional.normalize(atoms, dim=1).T).abs()


@torch.no_grad()
def evaluate(m, arm, task, W):
    z = torch.cat([m.encode(W["x"][i:i + 256]) for i in range(0, len(W["x"]), 256)]).transpose(1, 2)  # [n, L, M]
    s, a = W["s"][:, T0:T1], W["a"][:, T0:T1]
    atoms = m.W_dec.mean(-1)
    cos = cosines(atoms, W["F"])
    r = {"eauc": auc(cos.max(1).values),
         "live": float((m.tokens_since_fired <= m.cfg.dead_after_tokens).float().mean()),
         "codes_per_pos": float((z[:, T0:T1] != 0).sum(-1).float().mean())}
    if task == "den":
        r["r2_s"], r["r2_a"] = ridge(at(z, [0]), s), ridge(at(z, [0]), a)
        j = cos.argmax(1)
        u = at(z, [0])[..., j].reshape(-1, len(j)).double()
        for name, y in (("corr_a", a), ("corr_s", s)):
            y = y.reshape(-1, len(j)).double()
            uc, yc = u - u.mean(0), y - y.mean(0)
            r[name] = float(((uc * yc).sum(0) / (uc.norm(dim=0) * yc.norm(dim=0)).clamp_min(1e-12)).mean())
        for c in SEEN:  # controls from bt codes, or this conv arm's covering code
            if arm == "bt":
                r[f"window_{c}"] = ridge(at(z, SEEN[c]), s)
                r[f"covermean_{c}"] = ridge(at(z, COVER[c], mean=True), s)
        if arm != "bt":
            r["covering"] = ridge(at(z, COVER[arm], mean=True), s)
    else:
        r["gauc"] = auc(cosines(atoms, W["H"]).max(1).values)
        per_slot = torch.stack([cosines(m.W_dec[:, :, i], W["H"]) for i in range(m.W_dec.shape[-1])])
        r["gauc_maxslot"] = auc(per_slot.amax(0).max(1).values)
    return r


def main(seed, steps=STEPS, tasks=tuple(KS), n_train=32768, n_eval=2048, out="."):
    res = []
    for task in tasks:
        W = {k: (v.to(DEV) if v is not None else None) for k, v in
             world(task, seed, n_train if task == "den" else n_train // 2, n_eval).items()}
        if task == "den":
            s = W["s"][:, T0:T1]
            raw = {"x_t": ridge(at(W["x"], [0]), s), **{f"x_{c}": ridge(at(W["x"], SEEN[c]), s) for c in SEEN}}
            res.append({"task": task, "seed": seed, "arm": "raw", **raw})
        for k in KS[task]:
            for arm, (K, causal) in ARMS.items():
                t = time.time()
                m, mse = train(W["train"], K, causal, k, seed, steps)
                res.append({"task": task, "seed": seed, "arm": arm, "k": k, "train_mse": mse, **evaluate(m, arm, task, W)})
                print(json.dumps(res[-1]), f"{time.time() - t:.0f}s", flush=True)
                json.dump(res, open(f"{out}/res-s{seed}.json", "w"))
        del W


def read(out="."):
    R = [r for s in (0, 1, 2) for r in json.load(open(f"{out}/res-s{s}.json"))]
    pick = lambda task, arm, s: [r for r in R if r["task"] == task and r["arm"] == arm and r["seed"] == s]

    def best(task, arm, s, key):  # key r2-like [sel, test] chosen on sel; scalar keys take the max
        v = [r[key] for r in pick(task, arm, s)]
        return max(v)[1] if isinstance(v[0], list) else max(v)

    seeds = (0, 1, 2)
    raw = [pick("den", "raw", s)[0] for s in seeds]
    bt = [best("den", "bt", s, "r2_s") for s in seeds]
    summ = {"den": {"ceiling_x_t": [r["x_t"][1] for r in raw], "raw_window": {c: [r[f"x_{c}"][1] for r in raw] for c in SEEN},
                    "bt": bt, "gate": float(np.mean(bt)) >= 0.33}}
    for c in SEEN:
        v = [best("den", c, s, "r2_s") for s in seeds]
        win = [best("den", "bt", s, f"window_{c}") for s in seeds]
        summ["den"][c] = {"r2": v, "window_control": win,
                          "uses_context": all(a - r["x_t"][1] > 0.02 for a, r in zip(v, raw)),
                          "beats_one_token": all(a - b > 0.02 for a, b in zip(v, bt)),
                          "beats_window": all(a - b > 0.02 for a, b in zip(v, win)),
                          "covering": [best("den", c, s, "covering") for s in seeds],
                          "covering_control": [best("den", "bt", s, f"covermean_{c}") for s in seeds]}
    for task in ("cpl5", "cpl10"):
        bt = [best(task, "bt", s, "gauc") for s in seeds]
        e = {"bt": bt, "ceiling": float(np.mean(bt)) >= 0.97}
        if task == "cpl10":
            by_k = {k: float(np.mean([r["gauc"] for s in seeds for r in pick(task, "bt", s) if r["k"] == k])) for k in (1, 8)}
            e["gate"], e["bt_by_k"] = by_k[8] < by_k[1], by_k
        for c in SEEN:
            v = [best(task, c, s, "gauc") for s in seeds]
            e[c] = {"gauc": v, "beats_one_token": all(a - b > 0.02 for a, b in zip(v, bt))}
        summ[task] = e
    summ["live"] = {f"{t}/{a}": float(np.mean([r["live"] for r in R if r["task"] == t and r["arm"] == a])) for t in KS for a in ARMS}
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    read() if sys.argv[1] == "read" else main(int(sys.argv[1]))
