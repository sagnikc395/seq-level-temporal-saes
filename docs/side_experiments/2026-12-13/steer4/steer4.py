"""Steering test 4 per RULE.md: confirmation on the remaining untouched features, best effect within a fluency budget.
python steer4.py RESULTS_DIR OUT.json TEST1.json TEST3.json   (--selftest: checks the budget analysis on made-up curves)
            (--dry: random text and random dictionaries, tiny sizes, CPU ok: a code-path check only)"""
import json, sys
from pathlib import Path
import numpy as np
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from stsae.eval.core import load_run
from stsae.eval.motifs import classify, energy_profile
from stsae.models import build_model
from stsae.steer.clamping import ARMS, ClampSpec, _Clamper, _resolve_block, build_trajectory

MODEL, REV = "EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46"
DS_REV, SCALE, HS = "127bfedcd5047750df5ccf3a12979a47bfa0bafa", 1.1172482264715626, 9
L, P, AFTER, K = 256, 128, 32, 4
GS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
ALL_ARMS, B = (*ARMS, "static_batchtopk", "static_profile"), 10_000
LEVELS = (0.002, 0.005)                 # fluency budgets (nats)
ONE_DIRECTION = ("static_tau0", "time_averaged", "static_profile", "static_batchtopk")


def bh(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p)
    q = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[order] = np.minimum(q, 1)
    return out


def budget(cost, eff, level):
    """Best effect over all strengths (linear in between, from (0, 0)) whose fluency cost is within the budget."""
    fine = np.linspace(0, GS[-1], 1201)
    x = np.concatenate([[0.0], GS])
    c = np.interp(fine, x, np.concatenate([[0.0], np.maximum.accumulate(cost)]))
    return float(np.interp(fine, x, np.concatenate([[0.0], eff]))[c <= level].max())


def scores(eff, cost):
    """eff, cost: [motif, arm, g] -> [arm, level], plus each arm's peak in the last column."""
    e, c = eff.mean(0), cost.mean(0)
    return np.array([[budget(c[a], e[a], v) for v in (*LEVELS, np.inf)] for a in range(e.shape[0])])


def analyse(res, idx):
    point = scores(res["ordered"], res["fluency"])
    boot = np.stack([scores(res["ordered"][i], res["fluency"][i]) for i in idx])
    n = len(LEVELS)
    comps = []
    for a, arm in enumerate(ALL_ARMS[1:], 1):
        d = (boot[:, 0] - boot[:, a])[:, :n].mean(1)
        p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(idx) + 1), (np.sum(d >= 0) + 1) / (len(idx) + 1)))
        comps.append({"vs": arm, "diff": float((point[0] - point[a])[:n].mean()), "p": float(p),
                      "ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                      "by_level_and_peak": [float(x) for x in point[0] - point[a]],
                      "by_level_and_peak_ci": [[float(np.quantile((boot[:, 0] - boot[:, a])[:, j], q)) for q in (.025, .975)] for j in range(n + 1)]})
    for c, q in zip(comps, bh([c["p"] for c in comps])):
        c["bh_p"] = float(q)
    above = {c["vs"]: bool(c["diff"] > 0 and c["ci"][0] > 0 and c["bh_p"] < 0.05) for c in comps}
    first = above["random_kernel"] and all(above[x] for x in ONE_DIRECTION)
    verdicts = {"steering_shown": above["random_kernel"], "better_than_any_one_direction": first,
                "token_order_matters": first and above["shuffled_tau"], "above": above}
    return point, comps, verdicts


def selftest():
    g, n = np.array(GS), 20
    peaked = 4 - (g - 2) ** 2                                       # peaks at g = 2, then falls
    assert abs(budget(g * 0.001, peaked, 0.001) - 3) < 1e-6         # only g <= 1 is affordable
    assert abs(budget(g * 0.001, peaked, 0.005) - 4) < 1e-6         # the peak, not the value at cost 0.005
    res = {"ordered": np.broadcast_to(np.stack([peaked + 1] + [peaked] * 6), (n, 7, len(g))),
           "fluency": np.broadcast_to(np.stack([g * 0.001] * 7), (n, 7, len(g)))}
    point, comps, v = analyse(res, np.random.default_rng(0).integers(0, n, (200, n)))
    assert all(abs(c["diff"] - 1) < 1e-6 for c in comps) and v["token_order_matters"], comps
    res["ordered"] = np.broadcast_to(np.stack([peaked] * 7), (n, 7, len(g)))
    assert not analyse(res, np.random.default_rng(0).integers(0, n, (200, n)))[2]["steering_shown"]
    print("selftest ok")


def main():
    dry = False
    results, out_path, test1, test3 = sys.argv[1:]
    n_skip, n_bag, n_score, n_motifs, n_top = (300, 2000, 64, 200, 100)
    n_used = 128                                    # score documents of tests 1 and 3, left out here
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.float32).to(device).eval()
    if dry:
        ids = torch.randint(0, 50000, (n_bag + n_score, L), generator=torch.Generator().manual_seed(0))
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
            if len(rows) == n_skip + n_bag + n_used + n_score:
                break
        assert len(rows) == n_skip + n_bag + n_used + n_score, len(rows)
        ids = torch.tensor(rows[n_skip:])
        conv, _ = load_run(Path(results) / "bt16k-conv4-s0-b500M-nd", device)
        bt, _ = load_run(Path(results) / "bt16k-batchtopk-s0-b500M", device)
    bag, score = ids[:n_bag], ids[n_bag + (0 if dry else n_used):]
    assert len(score) == n_score
    W = conv.kernels().float()                      # [M, K, d]
    V = bt.kernels().float()[:, 0]                  # [M_bt, d]
    M = len(W)

    # --- bag slice: top firing positions per atom, firing counts, FVE, median norm
    top_v = torch.full((M, n_top), 0.0, device=device)
    top_i = torch.zeros((M, n_top), dtype=torch.long, device=device)        # doc * L + original position p
    fires = torch.zeros(M, device=device)
    norms, sse, sx2, m_pos, sx = [], 0.0, 0.0, 0.0, 0.0
    with torch.no_grad():
        for i in range(0, n_bag, 32):
            h = lm(bag[i:i + 32].to(device), output_hidden_states=True).hidden_states[HS]
            norms.append(h[:, 15:].norm(dim=-1).flatten().cpu())
            x = SCALE * h[:, 1:]                                            # x_s = c h_{s+1}
            z = conv.encode(x, use_threshold=True)                          # [B, M, 255]
            xr, v = conv.decode(z)[:, 14:].double(), x[:, 14:].double()
            sse += float((v - xr).pow(2).sum()); sx2 += float(v.pow(2).sum()); sx = sx + v.sum((0, 1)).cpu().numpy(); m_pos += v.shape[0] * v.shape[1]
            zg = z[:, :, 14:251]                                            # SAE index 14..250 -> p 15..251, so p+4 exists
            fires += (zg > 0).float().sum((0, 2))
            where = ((torch.arange(zg.shape[0], device=device) + i)[:, None] * L + torch.arange(15, 252, device=device)).flatten()
            vals = zg.permute(1, 0, 2).reshape(M, -1)
            v2, j = torch.cat([top_v, vals], 1).topk(n_top, 1)
            top_i = torch.where(j < n_top, top_i.gather(1, j.clamp(max=n_top - 1)), where[(j - n_top).clamp(min=0)])
            top_v = v2
    fve = 1 - sse / (sx2 - float((np.asarray(sx) ** 2).sum()) / m_pos)
    med = float(torch.cat(norms).median())
    print(f"bag slice: conv FVE {fve:.4f}  median norm {med:.2f}", flush=True)
    assert dry or fve > 0.6, "gate 4 failed"

    labels = np.array(classify(energy_profile(W).cpu()))
    ok = np.flatnonzero((labels != "onset") & (fires.cpu().numpy() >= n_top) & (top_v.min(1).values > 0).cpu().numpy() | dry)
    used = [json.load(open(p))["motifs"] for p in (test1, test3)]
    assert not set(used[0]) & set(used[1])
    used = used[0] + used[1]
    print(f"eligible now {len(ok)}, atoms already used {len(used)}", flush=True)
    assert np.isin(used, ok).all(), "an already-used atom is no longer eligible"
    left = np.setdiff1d(ok, used)
    motifs = np.sort(np.random.default_rng(2).choice(left, n_motifs, replace=False))
    print(f"{len(ok)} eligible atoms of {M}; {n_motifs} sampled", flush=True)
    flat = bag.flatten()
    bags = {int(m): [flat[top_i[m].cpu() + t + 1].to(device) for t in range(K)] for m in motifs}

    # gate 5: decode() writes kernels()[m, tau] at SAE index s + tau and nowhere else
    with torch.no_grad():
        for m in motifs:
            z = torch.zeros(1, M, 4 * K, device=device); z[0, m, K] = 1.0
            out_m = (conv.decode(z) - conv.decode(torch.zeros_like(z)))[0]
            assert float((out_m[K:2 * K] - W[m]).abs().max()) < 1e-5 and float(out_m[:K].abs().max()) < 1e-6 and float(out_m[2 * K:].abs().max()) < 1e-6, "gate 5 failed"
    print("gate 5 passes (kernel slice tau is written at offset +tau)", flush=True)

    # --- arms
    trajs, same_as_traj = {}, 0
    unit_v = V / V.norm(dim=1, keepdim=True).clamp_min(1e-8)
    for m in motifs:
        gen = torch.Generator().manual_seed(int(m))
        t = {a: build_trajectory(W, int(m), a, gen) for a in ARMS}
        mean = W[m].mean(0)
        j = int((unit_v @ (mean / mean.norm().clamp_min(1e-8))).argmax())
        s = unit_v[j:j + 1].expand(K, -1)
        t["static_batchtopk"] = s * (W[m].norm() / s.norm())
        t["static_profile"] = (mean / mean.norm().clamp_min(1e-8))[None] * W[m].norm(dim=1)[:, None]   # same energy per slot, one direction
        assert max(abs(float(v.norm()) - float(W[m].norm())) for v in t.values()) < 1e-5, "gate 3 failed"
        same_as_traj += int(torch.equal(t["shuffled_tau"], t["trajectory"]))
        trajs[int(m)] = t

    # --- scoring slice: only the first P + 4 + AFTER tokens matter (causal model)
    sc = score[:, :P + K + AFTER + 1].to(device)
    block = _resolve_block(lm, HS)

    def run(traj=None, alpha=0.0):
        handle = block.register_forward_hook(_Clamper(ClampSpec(HS, traj, alpha, P))) if traj is not None else None
        try:
            with torch.no_grad():
                h = lm.gpt_neox(sc[:, :-1]).last_hidden_state[:, P:]
                return torch.log_softmax(lm.get_output_embeddings()(h).float(), -1)            # [B, K + AFTER, vocab]
        finally:
            if handle is not None:
                handle.remove()

    clean = run()
    nxt = sc[:, P + 1:]                                                          # the real next token at P..P+K+AFTER-1
    clean_ce = -clean.gather(2, nxt[:, :, None])[:, :, 0]
    # gate 1 and 2
    probe = torch.randn(K, W.shape[2], generator=torch.Generator().manual_seed(1)).to(device)
    with torch.no_grad():
        h0 = lm(sc[:, :-1], output_hidden_states=True).hidden_states[HS]
        hk = block.register_forward_hook(_Clamper(ClampSpec(HS, probe, 1.0, P)))
        h1 = lm(sc[:, :-1], output_hidden_states=True).hidden_states[HS]
        hk.remove()
    err = float((h1[:, P:P + K] - h0[:, P:P + K] - probe).abs().max())
    assert err < 1e-3 * float(probe.norm()) and torch.equal(h1[:, :P], h0[:, :P]), f"gate 1 failed: {err}"
    assert torch.equal(run(probe, 0.0), clean), "gate 2 failed"
    print(f"gates 1-3 pass (hook error {err:.2e})", flush=True)

    res = {name: np.zeros((len(motifs), len(ALL_ARMS), len(GS))) for name in ("ordered", "pooled", "fluency")}
    for i, m in enumerate(motifs):
        b = bags[int(m)]
        pooled = torch.cat(b)
        for a, arm in enumerate(ALL_ARMS):
            for gi, g in enumerate(GS):
                lp = run(trajs[int(m)][arm], g * med)
                d = (lp[:, :K] - clean[:, :K]).mean(0)                           # [K, vocab], mean over documents
                res["ordered"][i, a, gi] = float(torch.stack([d[t, b[t]].mean() for t in range(K)]).mean())
                res["pooled"][i, a, gi] = float(d[:, pooled].mean())
                res["fluency"][i, a, gi] = float((-lp.gather(2, nxt[:, :, None])[:, :, 0] - clean_ce)[:, K:].mean())
        if i % 20 == 0:
            print(f"motif {i + 1}/{len(motifs)}", flush=True)

    np.savez(out_path + ".raw.npz", motifs=motifs, gs=GS, arms=ALL_ARMS, **res)     # before any analysis
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(motifs), (B, len(motifs)))
    point, comps, verdicts = analyse(res, idx)
    # secondary: test 1's fixed-strength averages on its five strengths, for replication
    old = [GS.index(g) for g in (0.5, 1.0, 2.0, 4.0, 8.0)]
    fixed = []
    for metric in ("ordered", "pooled", "fluency"):
        area = res[metric][:, :, old].mean(2)
        for a, arm in enumerate(ALL_ARMS[1:], 1):
            d = area[:, 0] - area[:, a]
            fixed.append({"metric": metric, "vs": arm, "diff": float(d.mean()),
                          "ci": [float(np.quantile(d[idx].mean(1), .025)), float(np.quantile(d[idx].mean(1), .975))]})
    out = {"conv_fve_bag": fve, "median_norm": med, "n_eligible": int(len(ok)), "motifs": [int(m) for m in motifs],
           "motif_labels": {l: int((labels[motifs] == l).sum()) for l in set(labels[motifs])}, "shuffled_equals_trajectory": same_as_traj,
           "gs": GS, "arms": ALL_ARMS, "levels": LEVELS, "budget_effect_and_peak": point.tolist(), "comparisons": comps, "verdicts": verdicts,
           "fixed_strength_comparisons": fixed,
           "mean_by_arm_and_g": {k: v.mean(0).tolist() for k, v in res.items()}, "per_motif": {k: v.tolist() for k, v in res.items()}}
    json.dump(out, open(out_path, "w"))
    for a, arm in enumerate(ALL_ARMS):
        print("budget 0.002, 0.005, peak", arm, [round(float(x), 4) for x in point[a]])
    for c in comps:
        print(c, flush=True)
    print(verdicts)

if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
