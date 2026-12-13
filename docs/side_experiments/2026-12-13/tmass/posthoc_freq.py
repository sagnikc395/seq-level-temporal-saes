"""POST HOC (written after tmass/RESULT.md). tmass statistics by firing-count quartile.  python posthoc_freq.py OUT.json RUN [RUN ...]"""
import json, os, sys
from pathlib import Path
import torch, yaml
from safetensors.torch import load_file
sys.path.insert(0, str(Path(os.environ["B"]) / "recheck"))
from recheck import encode, offsets
from tmass import stats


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
        rows = []
        for q, idx in enumerate(order.tensor_split(4), 1):
            r = stats(W, self_slot, idx)
            r.update(quartile=q, fires_median=float(count[idx].double().median()), share_of_firings=float(count[idx].sum()) / float(count.sum()))
            rows.append(r)
            print(f"{name:52s} q{q} fires {r['fires_median']:9.0f} of_all {r['share_of_firings']:.3f} eff_slots {r['eff_slots_median']:.2f} "
                  f"max_share {r['max_share_median']:.3f} parallel {r['parallel_median']:.3f}", flush=True)
        out[name] = rows
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
