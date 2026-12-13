"""tsmooth/RULE.md.  python tsmooth.py OUT.json"""
import json, os, sys
from pathlib import Path
import torch, yaml
import torch.nn.functional as F
from safetensors.torch import load_file
sys.path.insert(0, str(Path(os.environ["B"]) / "recheck"))
from recheck import encode, offsets
from stsae.data.activations import CachedShardLoader

G0 = 14
N_HI = 3277                                        # tsae.py: round(0.2 * 16384)
CONV = {"K4-k5": "bt16k-conv4-s{}-b50M-nd", "K4-k20": "bt16k-diag-convK4-k20-s{}-b50M-nd",
        "K4-k20-1M": "bt16k-diag-convK4-k20-dead1m-s{}-b50M-nd", "K2-k20-1M": "bt16k-diag-convK2-k20-dead1m-s{}-b50M-nd"}
BASE = {"bt": "bt16k-batchtopk-s{}-b50M", "bt-1M": "bt16k-diag-bt-k20-dead1m-s{}-b50M-nd", "tsae": "bt16k-tsae-s{}-b50M"}


def contrib(z, norms):
    """z [B, L, M], norms [M, K] -> [B, L, M]."""
    out = z * norms[:, 0]
    for tau in range(1, norms.shape[1]):
        out[:, tau:] += z[:, :-tau] * norms[:, tau]
    return out


def smooth(c):
    a, b = c[:, G0:-1], c[:, G0 + 1:]
    num = (a * b).sum(-1)
    den = a.norm(dim=-1).clamp_min(1e-8) * b.norm(dim=-1).clamp_min(1e-8)
    return float((num / den).mean())


@torch.no_grad()
def main():
    B, results, dev = Path(os.environ["B"]), Path(os.environ["RESULTS"]), "cuda"
    it = iter(CachedShardLoader(B / "acts525M", batch_size=16, device="cpu", dtype=torch.float32, seed=1234))
    train64 = [next(it).float() for _ in range(64)]
    held = torch.load(B / "ctx15" / "pile10k_hs9_nd.pt")

    def load(name):
        run = results / name
        m = json.loads((run / "metrics.json").read_text())
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        w = {k: v.to(dev) for k, v in load_file(str(run / "dictionary.safetensors")).items()}
        M, d, K = w["W_enc"].shape
        assert d == 768 and list(w["W_dec"].shape) == [M, K, d]
        return m, w, offsets(cfg, K)[0]

    def run_on(batches, w, pad, profiles, count=False):
        """Mean smoothness per profile; None means the dictionary's own norms."""
        own = w["W_dec"].norm(dim=-1)                                       # [M, K]
        sums = {k: 0.0 for k in profiles}
        fired = torch.zeros(own.shape[0], dtype=torch.long, device=dev)
        for x in batches:
            z = encode(x.to(dev), w, pad)
            fired += (z != 0).sum((0, 1))
            for k, p in profiles.items():
                sums[k] += smooth(contrib(z, own if p is None else p.expand(own.shape[0], -1)))
        out = {k: v / len(batches) for k, v in sums.items()}
        return (out, fired) if count else out

    def check_stored(name, m, w, pad):
        got = run_on(train64, w, pad, {"own": None})["own"]
        print(f"{name:52s} stored {m['smoothness']:.4f} recomputed {got:.4f}", flush=True)
        assert abs(got - m["smoothness"]) < 0.001, f"self-test 1 failed for {name}"

    out, profiles = {"conv": {}, "base": {}}, {}
    heldb = lambda m: [m["scale_c"] * held[i:i + 16, 1:] for i in range(0, len(held), 16)]
    for setting, pat in CONV.items():
        for s in range(3):
            name = pat.format(s)
            m, w, pad = load(name)
            check_stored(name, m, w, pad)
            vals, fired = run_on(heldb(m), w, pad, {"own": None}, count=True)
            norms = w["W_dec"].norm(dim=-1)
            prof = (fired.float() @ norms) / fired.sum()
            profiles[f"{setting}|{s}"] = prof
            out["conv"][f"{setting}|{s}"] = {"raw": vals["own"], "profile": (prof / prof.sum()).tolist()}
            print(f"  held-out {vals['own']:.4f}  profile {[round(v, 3) for v in (prof / prof.sum()).tolist()]}", flush=True)
    for arm, pat in BASE.items():
        for s in range(3):
            name = pat.format(s)
            m, w, pad = load(name)
            check_stored(name, m, w, pad)
            wanted = {"raw": None, "identity": torch.tensor([1.0, 0, 0, 0], device=dev)}
            wanted.update({k: v for k, v in profiles.items() if k.endswith(f"|{s}")})
            vals = run_on(heldb(m), w, pad, wanted)
            gap = abs(vals["identity"] - vals["raw"])
            assert gap < 1e-4, f"self-test 2 failed for {name}: {gap}, max |norm-1| {float((w['W_dec'].norm(dim=-1) - 1).abs().max())}"
            hi, empty, batches = 0.0, 0.0, heldb(m)
            for x in batches:
                z = encode(x.to(dev), w, pad)[:, :, :N_HI]
                hi += smooth(contrib(z, w["W_dec"].norm(dim=-1)[:N_HI]))
                empty += float((z[:, G0:] != 0).sum(-1).eq(0).double().mean())
            vals["hi_atoms"], vals["hi_empty"] = hi / len(batches), empty / len(batches)
            out["base"][f"{arm}|{s}"] = vals
            print("  " + "  ".join(f"{k} {v:.4f}" for k, v in vals.items()), flush=True)
    for setting in CONV:
        conv = [out["conv"][f"{setting}|{s}"]["raw"] for s in range(3)]
        smeared = [out["base"][f"{arm}|{s}"][f"{setting}|{s}"] for arm in BASE for s in range(3)]
        verdict = "beyond the smear" if min(conv) > max(smeared) else "mechanical" if max(conv) <= max(smeared) else "mixed"
        out.setdefault("verdict", {})[setting] = {"conv": conv, "smeared_min": min(smeared), "smeared_max": max(smeared), "verdict": verdict}
        tsae = [out["base"][f"tsae|{s}"][f"{setting}|{s}"] for s in range(3)]
        second = "beyond the smear" if min(conv) > max(tsae) else "mechanical" if max(conv) <= max(tsae) else "mixed"
        out["verdict"][setting].update(tsae_smeared=tsae, verdict_tsae_only=second)
        print(f"{setting:12s} conv {min(conv):.4f}-{max(conv):.4f}  smeared baselines {min(smeared):.4f}-{max(smeared):.4f}  {verdict}; "
              f"smeared T-SAE {min(tsae):.4f}-{max(tsae):.4f}  {second}", flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
