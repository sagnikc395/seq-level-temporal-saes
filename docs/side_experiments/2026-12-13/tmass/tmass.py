"""tmass/RULE.md.  python tmass.py OUT.json RUN [RUN ...]"""
import json, os, sys
from pathlib import Path
import torch, yaml
from safetensors.torch import load_file
sys.path.insert(0, str(Path(os.environ["B"]) / "recheck"))
from recheck import encode, offsets


def stats(W, self_slot, live):
    """W [M, K, d]."""
    W = W[live].double()
    e = W.pow(2).sum(-1)                                             # [n, K]
    p = e / e.sum(1, keepdim=True)
    off, top, eff = 1 - p[:, self_slot], p.max(1).values, 1 / p.pow(2).sum(1)
    u = W / W.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    num, den = torch.zeros_like(off), torch.zeros_like(off)
    for i in range(W.shape[1]):
        for j in range(i + 1, W.shape[1]):
            wt = p[:, i] * p[:, j]
            num += wt * (u[:, i] * u[:, j]).sum(-1).abs()
            den += wt
    med = lambda x: float(x.quantile(0.5))
    return {"n": int(W.shape[0]), "max_share_median": med(top), "eff_slots_median": med(eff), "collapsed": float((top > 0.9).double().mean()),
            "parallel_median": med(num / den.clamp_min(1e-12)), "off_median": med(off), "off_gt_half": float((off > 0.5).double().mean()),
            "slot_share": p.mean(0).tolist()}


def init_ref(M, d, K):
    torch.manual_seed(0)
    w = torch.randn(M, d, K).cumsum(dim=-1) / torch.arange(1, K + 1).sqrt()
    return (w / w.flatten(1).norm(dim=1)[:, None, None]).permute(0, 2, 1)


@torch.no_grad()
def main():
    B, results, dev = Path(os.environ["B"]), Path(os.environ["RESULTS"]), "cuda"
    held = {t: torch.load(B / "ctx15" / f"pile10k_hs9_{t}.pt") for t in ("nd",)}
    out = {}
    for name in sys.argv[2:]:
        run = results / name
        m = json.loads((run / "metrics.json").read_text())
        assert not str(m.get("model_revision", "")).startswith("582159a2"), "non-deduped runs only"
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        w = {k: v.to(dev) for k, v in load_file(str(run / "dictionary.safetensors")).items()}
        M, d, K = w["W_enc"].shape
        assert d == 768 and list(w["W_dec"].shape) == [M, K, d], (w["W_enc"].shape, w["W_dec"].shape)
        pad_left, self_slot = offsets(cfg, K)
        fired = torch.zeros(M, dtype=torch.bool, device=dev)
        h = held["nd"]
        for i in range(0, len(h), 16):
            z = encode((m["scale_c"] * h[i:i + 16, 1:]).to(dev), w, pad_left)
            fired |= (z != 0).any(0).any(0)
        W = w["W_dec"].cpu()
        out[name] = {"K": K, "causal": cfg["model"].get("causal", True), "self_slot": self_slot,
                     "live": stats(W, self_slot, fired.cpu()), "init": stats(init_ref(M, d, K), self_slot, torch.ones(M, dtype=torch.bool))}
        s = out[name]["live"]
        print(f"{name:52s} live {s['n']:5d} eff_slots {s['eff_slots_median']:.2f} max_share {s['max_share_median']:.3f} collapsed {s['collapsed']:.3f} parallel {s['parallel_median']:.3f} off {s['off_median']:.3f}", flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
