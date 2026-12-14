"""Follow-up steering tests per RULE.md.  python steer2.py RESULTS_DIR FIRST_TEST.json OUT.json      (--dry: random text and dictionaries)
From the first test's output only the motif list is read."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from stsae.eval.core import load_run
from stsae.models import build_model
from stsae.steer.clamping import ClampSpec, _Clamper, _resolve_block, build_trajectory

MODEL, REV = "EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46"
DS_REV, SCALE, HS = "127bfedcd5047750df5ccf3a12979a47bfa0bafa", 1.1172482264715626, 9
L, P, AFTER, K, PROMPT = 256, 128, 32, 4, 32
GS, B = (0.5, 1.0, 2.0, 4.0, 8.0), 10_000
ARMS_A = ("conv_trajectory", "bt_static", "conv_static_tau0", "bt_random")
ARMS_B = ("trajectory", "static_tau0", "static_batchtopk", "random_kernel", "static_profile")


def bh(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p)
    q = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[order] = np.minimum(q, 1)
    return out


def compare(area, arms, family, extra=()):
    """arm 0 minus each other arm, per metric [motif, arm]; extra = [(metric, a, b)] pairs; BH over the metrics named in family plus the extras."""
    rng = np.random.default_rng(42)
    n = len(next(iter(area.values())))
    idx = rng.integers(0, n, (B, n))
    out = []
    for metric, a0, a in [(m, 0, a) for m in area for a in range(1, len(arms))] + list(extra):
            v, arm = area[metric], arms[a]
            d = v[:, a0] - v[:, a]
            boot = d[idx].mean(1)
            p = min(1.0, 2 * min((np.sum(boot <= 0) + 1) / (B + 1), (np.sum(boot >= 0) + 1) / (B + 1)))
            out.append({"metric": metric, "arm": arms[a0], "vs": arm, "precondition": (metric, a0, a) in extra, "diff": float(d.mean()), "ci": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                        "p": float(p), "frac_motifs_higher": float((d > 0).mean())})
    fam = [c for c in out if c["metric"] in family or c["precondition"]]
    for c, q in zip(fam, bh([c["p"] for c in fam])):
        c["bh_p"] = float(q)
    return out


def main():
    dry = "--dry" in sys.argv
    results, first, out_path = [a for a in sys.argv[1:] if a != "--dry"]
    n_skip, n_bag, n_score, n_a, n_b, n_top, n_new = (0, 16, 4, 3, 3, 10, 4) if dry else (300, 2000, 64, 200, 100, 100, 32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.float32).to(device).eval()
    if dry:
        ids = torch.randint(0, 50000, (n_bag + n_score, L), generator=torch.Generator().manual_seed(0))
        torch.manual_seed(0)
        conv = build_model("conv", d_model=768, kernel_width=K, n_atoms=64, k=5)
        bt = build_model("batchtopk", d_model=768, n_atoms=128, k=20)
        for m in (conv, bt):
            m.threshold.fill_(0.1); m.to(device).eval()
    else:
        import pyarrow.parquet as pq
        from huggingface_hub import snapshot_download
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
        snap = snapshot_download("NeelNanda/pile-10k", repo_type="dataset", revision=DS_REV, local_files_only=True)
        [parquet] = sorted(Path(snap, "data").glob("train-*.parquet"))
        rows = []
        for text in pq.read_table(parquet, columns=["text"]).column("text").to_pylist():
            t = tok(text, add_special_tokens=False)["input_ids"]
            if len(t) >= L:
                rows.append(t[:L])
            if len(rows) == n_skip + n_bag + n_score:
                break
        assert len(rows) == n_skip + n_bag + n_score, len(rows)
        ids = torch.tensor(rows[n_skip:])
        conv, _ = load_run(Path(results) / "bt16k-conv4-s0-b500M-nd", device)
        bt, _ = load_run(Path(results) / "bt16k-batchtopk-s0-b500M", device)
    bag, score = ids[:n_bag], ids[n_bag:]
    W, V = conv.kernels().float(), bt.kernels().float()[:, 0]      # [M, K, d], [M_bt, d]

    # --- bag slice: top firing positions and counts for both dictionaries, median norm
    state = {name: [torch.zeros((n, n_top), device=device), torch.zeros((n, n_top), dtype=torch.long, device=device), torch.zeros(n, device=device)]
             for name, n in (("conv", len(W)), ("bt", len(V)))}
    norms = []
    with torch.no_grad():
        for i in range(0, n_bag, 32):
            h = lm(bag[i:i + 32].to(device), output_hidden_states=True).hidden_states[HS]
            norms.append(h[:, 15:].norm(dim=-1).flatten().cpu())
            x = SCALE * h[:, 1:]
            where = ((torch.arange(len(h), device=device) + i)[:, None] * L + torch.arange(15, 252, device=device)).flatten()
            for name, model in (("conv", conv), ("bt", bt)):
                top_v, top_i, fires = state[name]
                zg = model.encode(x, use_threshold=True)[:, :, 14:251]
                fires += (zg > 0).float().sum((0, 2))
                v2, j = torch.cat([top_v, zg.permute(1, 0, 2).reshape(len(top_v), -1)], 1).topk(n_top, 1)
                state[name] = [v2, torch.where(j < n_top, top_i.gather(1, j.clamp(max=n_top - 1)), where[(j - n_top).clamp(min=0)]), fires]
    med = float(torch.cat(norms).median())
    flat = bag.flatten()

    def eligible(name):
        v, _, fires = state[name]
        return np.flatnonzero(((fires >= n_top) & (v.min(1).values > 0)).cpu().numpy() | dry)

    def bags_of(name, m):
        return [flat[state[name][1][m].cpu() + t + 1].to(device) for t in range(K)]

    ok_bt, ok_conv = eligible("bt"), eligible("conv")
    atoms_a = np.sort(np.random.default_rng(0).choice(ok_bt, n_a, replace=False))
    unit_v = V / V.norm(dim=1, keepdim=True).clamp_min(1e-8)
    mean_w = W.mean(1)
    unit_w = mean_w / mean_w.norm(dim=1, keepdim=True).clamp_min(1e-8)
    block = _resolve_block(lm, HS)

    # ------------------------------------------------ A: targets chosen by BatchTopK
    sc = score[:, :P + K + AFTER + 1].to(device)

    def run(traj=None, alpha=0.0):
        handle = block.register_forward_hook(_Clamper(ClampSpec(HS, traj, alpha, P))) if traj is not None else None
        try:
            with torch.no_grad():
                h = lm.gpt_neox(sc[:, :-1]).last_hidden_state[:, P:]
                return torch.log_softmax(lm.get_output_embeddings()(h).float(), -1)
        finally:
            if handle is not None:
                handle.remove()

    clean = run()
    nxt = sc[:, P + 1:]
    clean_ce = -clean.gather(2, nxt[:, :, None])[:, :, 0]
    probe = torch.randn(K, W.shape[2], generator=torch.Generator().manual_seed(1)).to(device)
    with torch.no_grad():
        h0 = lm(sc[:, :-1], output_hidden_states=True).hidden_states[HS]
        hk = block.register_forward_hook(_Clamper(ClampSpec(HS, probe, 1.0, P)))
        h1 = lm(sc[:, :-1], output_hidden_states=True).hidden_states[HS]
        hk.remove()
        err = float((h1[:, P:P + K] - h0[:, P:P + K] - probe).abs().max())
        assert err < 1e-3 * float(probe.norm()) and torch.equal(h1[:, :P], h0[:, :P]), f"gate 1 failed: {err}"
        assert torch.equal(run(probe, 0.0), clean), "gate 2 failed"
        for m in range(3):
            z = torch.zeros(1, len(W), 4 * K, device=device); z[0, m, K] = 1.0
            o = (conv.decode(z) - conv.decode(torch.zeros_like(z)))[0]
            assert float((o[K:2 * K] - W[m]).abs().max()) < 1e-5 and float(o[:K].abs().max()) < 1e-6 and float(o[2 * K:].abs().max()) < 1e-6, "gate 5 failed"
    print(f"gates 1, 2, 5 pass; median norm {med:.2f}; eligible bt {len(ok_bt)}, conv {len(ok_conv)}", flush=True)

    res = {name: np.zeros((n_a, len(ARMS_A), len(GS))) for name in ("ordered", "pooled", "fluency")}
    partners = []
    for i, a_idx in enumerate(atoms_a):
        a_idx = int(a_idx)
        p = int(ok_conv[int((unit_w[torch.as_tensor(ok_conv, device=device)] @ unit_v[a_idx]).argmax())])
        partners.append(p)
        other = int(torch.randint(0, len(V), (1,), generator=torch.Generator().manual_seed(a_idx)).item())
        nrm = W[p].norm()
        rep = lambda j: unit_v[j:j + 1].expand(K, -1) * (nrm / np.sqrt(K))
        trajs = {"conv_trajectory": W[p], "bt_static": rep(a_idx), "conv_static_tau0": build_trajectory(W, p, "static_tau0"), "bt_random": rep(other)}
        assert max(abs(float(v.norm()) - float(nrm)) for v in trajs.values()) < 1e-5, "gate 3 failed"
        b = bags_of("bt", a_idx); pooled = torch.cat(b)
        for a, arm in enumerate(ARMS_A):
            for gi, g in enumerate(GS):
                lp = run(trajs[arm], g * med)
                d = (lp[:, :K] - clean[:, :K]).mean(0)
                res["ordered"][i, a, gi] = float(torch.stack([d[t, b[t]].mean() for t in range(K)]).mean())
                res["pooled"][i, a, gi] = float(d[:, pooled].mean())
                res["fluency"][i, a, gi] = float((-lp.gather(2, nxt[:, :, None])[:, :, 0] - clean_ce)[:, K:].mean())
        if i % 20 == 0:
            print(f"A motif {i + 1}/{n_a}", flush=True)
    area = {k: v.mean(2) for k, v in res.items()}
    out = {"dry": dry, "median_norm": med, "A": {"atoms": [int(a) for a in atoms_a], "partners": partners, "unique_partners": len(set(partners)),
           "arms": ARMS_A, "gs": GS, "mean_by_arm_and_g": {k: v.mean(0).tolist() for k, v in res.items()},
           "comparisons": compare(area, ARMS_A, ("ordered", "pooled"), [("ordered", 1, 3)]), "per_motif_area": {k: v.tolist() for k, v in area.items()}}}
    json.dump(out, open(out_path, "w"))
    for c in out["A"]["comparisons"]:
        if not dry:
            print("A", c, flush=True)

    # ------------------------------------------------ B: generation
    motifs = [int(m) for m in (eligible("conv")[:n_b] if dry else json.load(open(first))["motifs"][:n_b])]
    assert dry or set(motifs) <= set(ok_conv.tolist()), "first test's motifs are not eligible here: the bag slice differs"
    prompt = score[:, :PROMPT].to(device)

    def generate(traj=None, alpha=0.0):
        handle = block.register_forward_hook(_Clamper(ClampSpec(HS, traj, alpha, PROMPT - K))) if traj is not None else None
        try:
            with torch.no_grad():
                o = lm(prompt, use_cache=True)
                new = [o.logits[:, -1].argmax(-1)]
                for _ in range(n_new - 1):
                    o = lm(new[-1][:, None], past_key_values=o.past_key_values, use_cache=True)
                    new.append(o.logits[:, -1].argmax(-1))
        finally:
            if handle is not None:
                handle.remove()
        return torch.stack(new, 1)

    def nll(new):
        """unsteered model's mean next-token cross-entropy over the generated tokens"""
        with torch.no_grad():
            full = torch.cat([prompt, new], 1)
            lp = torch.log_softmax(lm(full[:, :-1]).logits[:, PROMPT - 1:].float(), -1)
        return float(-lp.gather(2, new[:, :, None]).mean())

    base = generate()
    assert torch.equal(generate(probe, 0.0), base), "gate 6 failed: strength zero changes the generation"
    base_nll = nll(base)
    print("gate 6 passes", flush=True)
    res = {name: np.zeros((len(motifs), len(ARMS_B), len(GS))) for name in ("success", "fluency")}
    for i, m in enumerate(motifs):
        gen = torch.Generator().manual_seed(m)
        trajs = {a: build_trajectory(W, m, a, gen) for a in ("trajectory", "static_tau0", "random_kernel")}
        mean = W[m].mean(0)
        j = int((unit_v @ (mean / mean.norm().clamp_min(1e-8))).argmax())
        trajs["static_batchtopk"] = unit_v[j:j + 1].expand(K, -1) * (W[m].norm() / np.sqrt(K))
        trajs["static_profile"] = (mean / mean.norm().clamp_min(1e-8))[None] * W[m].norm(dim=1)[:, None]      # same energy per slot, one direction
        assert max(abs(float(v.norm()) - float(W[m].norm())) for v in trajs.values()) < 1e-5, "gate 3 failed"
        inbag = torch.zeros(lm.config.vocab_size, dtype=torch.bool, device=device)
        inbag[torch.cat(bags_of("conv", m))] = True
        base_hit = float(inbag[base].float().mean())
        for a, arm in enumerate(ARMS_B):
            for gi, g in enumerate(GS):
                new = generate(trajs[arm], g * med)
                res["success"][i, a, gi] = float(inbag[new].float().mean()) - base_hit
                res["fluency"][i, a, gi] = nll(new) - base_nll
        if i % 10 == 0:
            print(f"B motif {i + 1}/{len(motifs)}", flush=True)
    area = {k: v.mean(2) for k, v in res.items()}
    out["B"] = {"motifs": motifs, "arms": ARMS_B, "gs": GS, "base_nll": base_nll, "mean_by_arm_and_g": {k: v.mean(0).tolist() for k, v in res.items()},
                "comparisons": compare(area, ARMS_B, ("success",)), "per_motif_area": {k: v.tolist() for k, v in area.items()}}
    json.dump(out, open(out_path, "w"))
    for c in out["B"]["comparisons"]:
        if not dry:
            print("B", c, flush=True)


if __name__ == "__main__":
    main()
