"""Kernel classification for the motif control. See DIAG_RULE.md."""
import collections, json

import torch

from motif import world
from synth import T0, T1, train


def classify(W, D):  # W [M, d, K], D [10, 4, d] unit orthonormal
    out = []
    for w in W:
        e = w.pow(2).sum(0)
        e = e / e.sum()
        cos = D.reshape(40, -1) @ torch.nn.functional.normalize(w, dim=0)  # [40, K]
        groups, strong = collections.defaultdict(list), []
        for tau in range(w.shape[1]):
            c, i = cos[:, tau].abs().max(0)
            if e[tau] >= 0.1 and c >= 0.7:
                strong.append(tau)
                groups[(int(i) // 4, tau - int(i) % 4)].append(tau)
        if not groups:
            out.append(("weak", -1, 0, 0))
            continue
        (m, off), slots = max(groups.items(), key=lambda g: float(sum(e[t] for t in g[1])))
        if len(slots) == 1:
            cls = "single" if len(strong) == 1 and e[slots[0]] >= 0.7 else "mixed" if len(groups) > 1 else "weak"
        elif off:
            cls = "shifted"
        else:
            cls = "exact" if len(slots) == 4 else "partial"
        out.append((cls, m, off, len(groups)))
    return out


def main(steps=8000, seeds=(0, 1, 2), out=".", **kw):
    res = []
    for seed in seeds:
        tr, ev, D = world("motif", seed, **kw)
        for name, causal in (("conv4c", True), ("conv4n", False)):
            for M in (10, 40):
                m, mse = train(tr, 4, causal, 0.5, seed, steps, n_atoms=M)
                W = m.W_dec.detach()
                torch.save(W.cpu(), f"{out}/W-{name}-M{M}-s{seed}.pt")
                c = classify(W, D)
                exact = [mm for cls, mm, *_ in c if cls == "exact"]
                weak = {mm for cls, mm, *_ in c if cls in ("shifted", "partial")} - set(exact)
                with torch.no_grad():  # as motif.score, but for any M
                    o = [m(ev[i:i + 256]) for i in range(0, len(ev), 256)]
                    y, hat = ev[:, T0:T1], torch.cat([p.x_hat for p in o])[:, T0:T1]
                    fve = float(1 - (y - hat).pow(2).sum() / (y - y.mean((0, 1))).pow(2).sum())
                    codes = float((torch.cat([p.acts for p in o])[:, :, T0:T1] != 0).sum(1).float().mean())
                    flat = torch.nn.functional.normalize(W.permute(0, 2, 1).reshape(M, -1), dim=1)
                    best = (torch.nn.functional.normalize(D.reshape(10, -1), dim=1) @ flat.T).abs().max(1).values
                res.append({"arm": name, "M": M, "seed": seed, "train_mse": mse, "classes": dict(collections.Counter(x[0] for x in c)),
                            "offsets": sorted(o for cls, _, o, _ in c if cls == "shifted"), "motifs_exact": len(set(exact)),
                            "kernels_in_2plus_groups": sum(x[3] > 1 for x in c), "fve": fve, "codes_per_pos": codes,
                            "motif_cos_each": [round(float(v), 3) for v in best], "motifs_cos99": int((best >= 0.99).sum()),
                            "duplicate_exact": len(exact) - len(set(exact)), "motifs_only_shifted_or_partial": len(weak)})
                print(json.dumps(res[-1]), flush=True)
                json.dump(res, open(f"{out}/diag.json", "w"), indent=1)


if __name__ == "__main__":
    main()
