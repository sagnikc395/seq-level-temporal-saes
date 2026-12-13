"""tmass/RULE_init.md (post hoc).  python posthoc_init.py OUT.json RUN [RUN ...]"""
import json, os, sys
from pathlib import Path
import torch, yaml
from safetensors.torch import load_file
sys.path.insert(0, str(Path(os.environ["B"]) / "recheck"))
from recheck import encode, offsets


def start(seed, M, d, K):
    """The decoder ConvSAE._init_weights builds right after torch.manual_seed(seed).  [M, K, d]."""
    torch.manual_seed(seed)
    w = torch.randn(M, d, K).cumsum(dim=-1) / torch.arange(1, K + 1).sqrt()
    w = w / w.flatten(1).norm(dim=1).clamp_min(1e-8)[:, None, None]
    return w.permute(0, 2, 1)


def cos(a, b):
    a, b = a.flatten(1).double(), b.flatten(1).double()
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)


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
        count = torch.zeros(M, dtype=torch.long, device=dev)
        h = held["nd"]
        for i in range(0, len(h), 16):
            z = encode((m["scale_c"] * h[i:i + 16, 1:]).to(dev), w, pad_left)
            count += (z != 0).sum((0, 1))
        W, count = w["W_dec"].cpu(), count.cpu()
        live = count.nonzero()[:, 0]
        order = live[count[live].argsort(stable=True)]                 # rarest first
        W0 = start(cfg["seed"], M, d, K)
        off = [t for t in range(K) if t != self_slot]
        full, kept = cos(W, W0), cos(W[:, off], W0[:, off]) ** 2
        ctrl = cos(W[:, off], W0.roll(1, 0)[:, off]) ** 2
        fctrl = cos(W, W0.roll(1, 0)).abs()
        own = cos(W[:, [self_slot]], W0[:, [self_slot]]) ** 2
        rare = order.tensor_split(4)[0]
        rebuilt = bool(full[rare].median() >= 10 * fctrl[rare].median())
        print(f"{name:52s} rebuild {'ok' if rebuilt else 'FAILED'} (rarest full_cos {float(full[rare].median()):.3f}, control {float(fctrl[rare].median()):.4f})", flush=True)
        rows = []
        for q, idx in enumerate(order.tensor_split(4), 1):
            r = {"quartile": q, "n": len(idx), "fires_median": float(count[idx].double().median()),
                 "full_cos": float(full[idx].median()), "off_retained": float(kept[idx].median()), "control": float(ctrl[idx].median()),
                 "full_control": float(fctrl[idx].median()), "self_retained": float(own[idx].median()), "rebuilt": rebuilt}
            rows.append(r)
            print(f"{name:52s} q{q} fires {r['fires_median']:9.0f} full_cos {r['full_cos']:.3f} off_retained {r['off_retained']:.3f} self_retained {r['self_retained']:.3f} control {r['control']:.4f}", flush=True)
        out[name] = rows
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
