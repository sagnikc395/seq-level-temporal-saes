"""Independent recomputation per RULE.md.  python recheck.py OUT.json      (--selftest: own encode/decode against the repo's on random weights)"""
import json, os, sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file

MODELS = {"nd": ("EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46"),
          "dd": ("EleutherAI/pythia-160m-deduped", "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e")}
G0, L, HS = 14, 256, 9                       # first SAE index of G; window length; hidden_states index


def encode(x, w, pad_left):
    """x [B, L, d] -> z [B, L, M].  Position s reads x[s - pad_left .. s - pad_left + K - 1], zeros outside."""
    b, n, d = x.shape
    K = w["W_enc"].shape[2]
    xc = torch.zeros(b, n + K - 1, d, device=x.device, dtype=x.dtype)
    xc[:, pad_left:pad_left + n] = x - w["b_dec"]
    pre = w["b_enc"].expand(b, n, -1).clone()
    for j in range(K):
        pre += xc[:, j:j + n] @ w["W_enc"][:, :, j].T
    return torch.where(pre > w["threshold"], pre.clamp_min(0), torch.zeros_like(pre))


def decode(z, w, offset):
    """x_hat[s] = b_dec + sum_tau z[s + offset - tau] @ W_dec[:, tau]."""
    b, n, _ = z.shape
    out = w["b_dec"].expand(b, n, -1).clone()
    for tau in range(w["W_dec"].shape[1]):
        y, shift = z @ w["W_dec"][:, tau], tau - offset
        if shift >= 0:
            out[:, shift:] += y[:, :n - shift]
        else:
            out[:, :n + shift] += y[:, -shift:]
    return out


def offsets(cfg, K):
    causal = cfg["model"].get("causal", True)
    return (K - 1, 0) if causal else ((K - 1) // 2, (K - 1) // 2)


def score(batches, w, pad_left, offset):
    """FVE on G (per-batch mean as evaluate.py, and pooled), L0, writes on G, live fraction."""
    per_batch, sse, sx2, sx, n, l0, writes, fired = [], 0.0, 0.0, 0.0, 0, 0.0, 0.0, None
    K = w["W_enc"].shape[2]
    for x in batches:
        x = x.to(w["b_dec"].device)
        z = encode(x, w, pad_left)
        v = x[:, G0:].double(); r = v - decode(z, w, offset)[:, G0:].double()
        e = float(r.pow(2).sum()); per_batch.append(1 - e / float((v - v.mean((0, 1))).pow(2).sum()))
        sse += e; sx2 += float(v.pow(2).sum()); sx = sx + v.sum((0, 1)); n += v.shape[0] * v.shape[1]
        active = (z != 0).sum(-1).double()                                       # [B, L]
        l0 += float(active.mean())
        ws = sum(torch.nn.functional.pad(active, (t, 0))[:, :active.shape[1]] for t in range(K))
        writes += float(ws[:, G0:].mean())
        f = (z != 0).any(0).any(0); fired = f if fired is None else fired | f
    return {"fve": float(np.mean(per_batch)), "fve_pooled": 1 - sse / (sx2 - float(sx.pow(2).sum()) / n),
            "l0": l0 / len(batches), "writes": writes / len(batches), "alive": float(fired.float().mean())}


def ce_scores(lm, ids, h_clean_c, w, pad_left, offset, scale):
    """CE with the reconstruction (and zeros) patched in, for patch-all and patch-G.  ids [B, 256]."""
    block = lm.gpt_neox.layers[HS - 1]
    x = scale * h_clean_c[:, 1:]
    recon = decode(encode(x, w, pad_left), w, offset) / scale

    def ce(start, value, score_from):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h.clone(); h[:, start:] = value[:, start - 1:]
            return (h,) + out[1:] if isinstance(out, tuple) else h
        handle = None if value is None else block.register_forward_hook(hook)
        lp = torch.log_softmax(lm(ids).logits[:, :-1].float(), -1)
        if handle is not None:
            handle.remove()
        return float(-lp.gather(2, ids[:, 1:, None])[:, score_from:].mean())

    out = {}
    for name, start, frm in (("all", 1, 0), ("G", G0 + 1, G0 + 1)):
        c, r, z = ce(start, None, frm), ce(start, recon, frm), ce(start, torch.zeros_like(recon), frm)
        out[name] = (c, r, z)
    return out


def selftest():
    from stsae.models import build_model
    torch.manual_seed(0)
    x = torch.randn(2, 40, 768)
    for arm, kw in (("conv", {"kernel_width": 4, "causal": True}), ("conv", {"kernel_width": 4, "causal": False}), ("batchtopk", {})):
        m = build_model(arm, d_model=768, n_atoms=32, k=5, **kw).eval()
        with torch.no_grad():
            m.b_dec.copy_(torch.randn(768) * 0.1); m.threshold.fill_(0.3)
        K = kw.get("kernel_width", 1)
        w = {"b_enc": m.b_enc.data, "b_dec": m.b_dec.data, "threshold": m.threshold,
             "W_enc": m.W_enc.data if m.W_enc.ndim == 3 else m.W_enc.data[:, :, None],
             "W_dec": m.W_dec.data.permute(0, 2, 1) if m.W_dec.ndim == 3 else m.W_dec.data[:, None]}
        pl, off = offsets({"model": kw}, K)
        with torch.no_grad():
            z_repo = m.encode(x, use_threshold=True)
            dz = float((encode(x, w, pl).transpose(1, 2) - z_repo).abs().max())
            dx = float((decode(encode(x, w, pl), w, off) - m.decode(z_repo)).abs().max())
        print(arm, kw, "max |z diff|", f"{dz:.2e}", "max |xhat diff|", f"{dx:.2e}", "active", int((z_repo != 0).sum()))
        assert dz < 1e-4 and dx < 1e-4


@torch.no_grad()
def main():
    if "--selftest" in sys.argv:
        return selftest()
    import yaml, pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from stsae.data.activations import CachedShardLoader

    B, results = Path(os.environ["B"]), Path(os.environ["RESULTS"])
    acts = {"nd": B / "acts525M", "dd": B / "acts525M_dd"}
    dev = "cuda"
    batches, held, lms, ids = {}, {}, {}, {}
    out = {}
    runs = []
    for run in sorted(results.iterdir()):
        mf = run / "metrics.json"
        if (run / "dictionary.safetensors").exists() and mf.exists():
            m = json.loads(mf.read_text())
            if "n_positions_G" in m and "-hs8" not in run.name:      # written only by evaluate, so never a run still training
                runs.append((run, m))
    snap = snapshot_download("NeelNanda/pile-10k", repo_type="dataset", revision="127bfedcd5047750df5ccf3a12979a47bfa0bafa", local_files_only=True)
    texts = pq.read_table(sorted(Path(snap, "data").glob("train-*.parquet"))[0], columns=["text"]).column("text").to_pylist()
    for run, m in runs:
        tag = "dd" if str(m.get("model_revision", "")).startswith("582159a2") else "nd"
        scale = m["scale_c"]
        if tag not in batches:
            it = iter(CachedShardLoader(acts[tag], batch_size=16, device="cpu", dtype=torch.float32, seed=1234))
            batches[tag] = [next(it).float() for _ in range(64)]
            h = torch.load(B / "ctx15" / f"pile10k_hs9_{tag}.pt")
            meta = json.loads((B / "ctx15" / f"pile10k_hs9_{tag}.pt.json").read_text())
            tok = AutoTokenizer.from_pretrained(MODELS[tag][0], revision=MODELS[tag][1])
            ids[tag] = torch.tensor([tok(texts[i], add_special_tokens=False)["input_ids"][:L] for i in meta["doc_indices"][:128]])
            held[tag] = h
            lms[tag] = AutoModelForCausalLM.from_pretrained(MODELS[tag][0], revision=MODELS[tag][1], torch_dtype=torch.float32).to(dev).eval()
            got = lms[tag](ids[tag][:8].to(dev), output_hidden_states=True).hidden_states[HS].cpu()
            assert (got - h[:8]).abs().max() < 1e-2, "held-out activations do not match a fresh forward pass"
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        w = {k: v.to(dev) for k, v in load_file(str(run / "dictionary.safetensors")).items()}
        pl, off = offsets(cfg, w["W_enc"].shape[2])
        same = score(batches[tag], w, pl, off)
        other = score([scale * held[tag][i:i + 16, 1:] for i in range(0, len(held[tag]), 16)], w, pl, off)
        sums = {}
        for i in range(0, 128, 16):
            part = ids[tag][i:i + 16].to(dev)
            for k, v in ce_scores(lms[tag], part, held[tag][i:i + 16].to(dev), w, pl, off, scale).items():
                sums[k] = sums.get(k, 0) + np.array(v) / 8
        ce = {k: {"clean": v[0], "recon": v[1], "zero": v[2], "recovered": float(1 - (v[1] - v[0]) / (v[2] - v[0]))} for k, v in sums.items()}
        stored = {"fve": m["fve"], "l0": m.get("trace_l0"), "writes": m.get("measured_writes_mean"), "alive": m.get("frac_alive"), "ce_recovered": m.get("loss_recovered")}
        tol = {"fve": 0.001, "l0": 0.05, "writes": 0.1, "alive": 0.005}
        bad = [k for k, t in tol.items() if stored[k] is None or abs(same[k] - stored[k]) >= t]
        out[run.name] = {"tag": tag, "stored": stored, "same_windows": same, "other_text": other, "ce": ce, "failed": bad}
        print(f"{run.name:52s} fve {same['fve']:.4f} (stored {m['fve']:.4f}) other {other['fve_pooled']:.4f}  ce_all {ce['all']['recovered']:.3f} ce_G {ce['G']['recovered']:.3f}  {'FAIL ' + ','.join(bad) if bad else 'ok'}", flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
