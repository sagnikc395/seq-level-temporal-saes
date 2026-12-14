"""Positive control: planted 4-step motifs. See RULE.md. `python motif.py` runs all seeds."""
import json, sys

import torch

from synth import DEV, L, T0, T1, train


def world(kind, seed, n_train=32768, n_eval=2048):
    g = torch.Generator().manual_seed(2000 + seed)
    n = n_train + n_eval
    D = torch.linalg.qr(torch.randn(40, 40, generator=g))[0].T.reshape(10, 4, 40)
    fire = lambda m: (torch.rand(n, L + 3, m, generator=g) < 0.05).float() * (1 + 0.15 * torch.randn(n, L + 3, m, generator=g)).abs()
    if kind == "motif":
        z = fire(10)  # onsets from t = -3, so early positions already carry motif tails
        x = sum(z[:, 3 - tau:3 - tau + L] @ D[:, tau] for tau in range(4))
    else:
        x = fire(40)[:, :L] @ D.reshape(40, 40)
    return x[:n_train].to(DEV), x[n_train:].to(DEV), D.to(DEV)


@torch.no_grad()
def score(m, x, D):
    y = x[:, T0:T1]
    out = [m(x[i:i + 256]) for i in range(0, len(x), 256)]
    hat = torch.cat([o.x_hat for o in out])[:, T0:T1]
    z = torch.cat([o.acts for o in out])[:, :, T0:T1]
    r = {"codes_per_pos": float((z != 0).sum(1).float().mean()), "fve": float(1 - (y - hat).pow(2).sum() / (y - y.mean((0, 1))).pow(2).sum()),
         "live": float((m.tokens_since_fired <= m.cfg.dead_after_tokens).float().mean())}
    if m.cfg.kernel_width == 4:
        W = torch.nn.functional.normalize(m.W_dec.permute(0, 2, 1).reshape(10, -1), dim=1)
        best = (torch.nn.functional.normalize(D.reshape(10, -1), dim=1) @ W.T).abs().max(1).values
        r["motif_cos"], r["motif_cos_each"] = float(best.mean()), [round(float(v), 3) for v in best]
    return r


def main(steps=8000, seeds=(0, 1, 2), out="motif.json", **kw):
    arms = [("conv4c", 4, True, 0.5, 10), ("conv4n", 4, False, 0.5, 10), ("bt_picks", 1, True, 0.5, 40), ("bt_writes", 1, True, 2, 40)]
    res = []
    for kind in ("motif", "loose"):
        for seed in seeds:
            tr, ev, D = world(kind, seed, **kw)
            for name, K, causal, k, M in arms:
                m, mse = train(tr, K, causal, k, seed, steps, n_atoms=M)
                res.append({"data": kind, "seed": seed, "arm": name, "train_mse": mse, **score(m, ev, D)})
                print(json.dumps(res[-1]), flush=True)
                json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
