"""Sparse probing on structural at 20 codes, per RULE.md (probe20). Adapted from docs/side_experiments/2026-12-12/probe/probe_conv.py.
python probe_conv.py DATA.jsonl RESULTS_DIR OUT.json            (--dry: random dictionaries, shuffled labels, no gates: a code-path check only)"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM

from stsae.eval.core import load_run
from stsae.measure.probes import fit_logistic_probe_cv
from stsae.models import build_model

SHA = "417363101f97dec255caadee35af9e07f65deb9c4322a0ef11fd5890b4bea4c1"
MODEL, REV, SCALE, HS = "EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46", 1.1172482264715626, 9
KS, SEEDS, B = (1, 5, 20), (0, 1, 2), 10_000
BT, CONV = "bt16k-diag-bt-k20-dead1m-s{}-b50M-nd", "bt16k-diag-convK4-k20-dead1m-s{}-b50M-nd"
TSAE = "bt16k-tsae-s{}-b50M"
ORDER, SHUF = "bt16k-diag-convK4-k20-dead1m-s0-b50M-nd", "bt16k-diag-convK4-k20-shuffled-dead1m-s0-b50M-nd"


def weighted_aucs(score, y, W):
    """AUROC of one score vector under each row of weights W [B, n]; ties count one half."""
    order = np.argsort(score, kind="stable")
    s, yy, W = score[order], y[order], W[:, order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    pos = np.add.reduceat(W * yy, starts, axis=1)
    neg = np.add.reduceat(W * (1 - yy), starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    return (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))


def bh(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p)
    q = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[order] = np.minimum(q, 1)
    return out


def probe(X, y, split, cl, k=None):
    """Fit on fit (top-k features by class-mean difference if k), return scores on select and test."""
    fit = split == "fit"
    cols = np.arange(X.shape[1])
    if k is not None:
        d = np.abs(X[fit][y[fit] == 1].mean(0) - X[fit][y[fit] == 0].mean(0))
        cols = np.argsort(-d, kind="stable")[:k]
    model, scaler, best_c, *_ = fit_logistic_probe_cv(X[fit][:, cols], y[fit], cl[fit])
    out = {s: model.predict_proba(scaler.transform(X[split == s][:, cols]))[:, 1] for s in ("select", "test")}
    return {**out, "C": best_c, "features": [int(c) for c in cols] if k is not None else None}


def main():
    dry = "--dry" in sys.argv
    data, results, out_path = [a for a in sys.argv[1:] if a != "--dry"]
    assert hashlib.sha256(Path(data).read_bytes()).hexdigest() == SHA, "not the frozen structural file"
    R = [json.loads(l) for l in open(data)]
    if dry:
        R = [r for sp in ("fit", "select", "test") for r in [x for x in R if x["split"] == sp][:120]]
    ids = torch.tensor([r["token_ids"] for r in R])
    t = np.array([r["t"] for r in R])
    y = np.array([int(r["label"]) for r in R])
    split, cl = np.array([r["split"] for r in R]), np.array([r["doc_id"] for r in R])
    if dry:
        y = np.random.default_rng(0).permutation(y)
    assert t.min() >= 15 and ids.shape[1] == 256
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.float32).to(device).eval()
    with torch.no_grad():
        H = torch.cat([lm(ids[i:i + 32].to(device), output_hidden_states=True).hidden_states[HS].cpu() for i in range(0, len(R), 32)])
    del lm
    n = np.arange(len(R))
    test = split == "test"
    out = {"n_items": len(R), "dry": dry}

    # gate 2: raw hidden states, all features
    raw = {tau: probe(H[n, t - tau].numpy(), y, split, cl) for tau in range(4)}
    tau_raw = max(range(4), key=lambda a: (roc_auc_score(y[split == "select"], raw[a]["select"]), -a))
    window = probe(np.concatenate([H[n, t - tau].numpy() for tau in (3, 2, 1, 0)], 1), y, split, cl)
    sel = split == "select"
    out["raw"] = {"tau_star": tau_raw, "select_by_tau": [roc_auc_score(y[sel], raw[a]["select"]) for a in range(4)],
                  "window_select_auroc": roc_auc_score(y[sel], window["select"]), "single_test_auroc": roc_auc_score(y[test], raw[tau_raw]["test"]),
                  "window_test_auroc": roc_auc_score(y[test], window["test"]), "C": [raw[a]["C"] for a in range(4)] + [window["C"]]}
    print("raw", out["raw"], flush=True)
    if not dry:
        got = out["raw"]["select_by_tau"] + [out["raw"][a] for a in ("window_select_auroc", "single_test_auroc", "window_test_auroc")]
        want = [0.74442, 0.7436, 0.754712, 0.778944, 0.804184, 0.754712, 0.783396]        # Stage 1 run s1-structural-v1_20261109
        assert tau_raw == 3 and max(abs(a - b) for a, b in zip(got, want)) < 0.003, f"gate 2 failed: {got}"

    x = H[:, 1:] * SCALE                                     # x_s = c h_{s+1}; original position p is SAE index p - 1
    def codes(run, taus):
        """codes[tau] [n, M] at SAE index t-1-tau, plus FVE and L0 on positions p >= 15."""
        if dry:
            torch.manual_seed(int(hashlib.sha256(run.encode()).hexdigest()[:8], 16))
            conv = "conv" in run
            model = build_model("conv" if conv else "batchtopk", d_model=768, **({"kernel_width": 4, "n_atoms": 256, "k": 5} if conv else {"n_atoms": 512, "k": 20}))
            model.threshold.fill_(0.5); model = model.to(device).eval()
        else:
            model, _ = load_run(Path(results) / run, device)
        got = {tau: [] for tau in taus}
        sse = sx = sx2 = l0 = m = 0.0
        with torch.no_grad():
            for i in range(0, len(R), 32):
                xb = x[i:i + 32].to(device)
                z = model.encode(xb, use_threshold=True)                 # [B, M, L]
                xr = model.decode(z)[:, 14:].double(); v = xb[:, 14:].double()
                sse += float((v - xr).pow(2).sum()); sx2 = sx2 + float(v.pow(2).sum()); sx = sx + v.sum((0, 1)).cpu().numpy()
                l0 += float((z[:, :, 14:] != 0).sum()); m += v.shape[0] * v.shape[1]
                rows = torch.arange(len(xb))
                for tau in taus:
                    got[tau].append(z[rows, :, torch.as_tensor(t[i:i + 32] - 1 - tau)].cpu())
        fve = 1 - sse / (sx2 - float((np.asarray(sx) ** 2).sum()) / m)
        info = {"fve": fve, "l0": l0 / m}
        print(run, info, flush=True)
        if not dry and run != SHUF:
            assert fve > 0.6, f"gate 3 failed for {run}"
        return {tau: torch.cat(v).numpy().astype(np.float32) for tau, v in got.items()}, info

    cache = {}
    for s in SEEDS:
        cache[BT.format(s)] = codes(BT.format(s), range(4))
        cache[TSAE.format(s)] = codes(TSAE.format(s), range(4))
        cache[CONV.format(s)] = codes(CONV.format(s), [0])
    cache[ORDER], cache[SHUF] = codes(ORDER, [0]), codes(SHUF, [0])
    out["dictionaries"] = {run: info for run, (_, info) in cache.items()}

    scores, out["probes"] = {}, {}
    for k in KS:
        for s in SEEDS:
            z = cache[BT.format(s)][0]
            ones = {tau: probe(z[tau], y, split, cl, k) for tau in range(4)}
            tau = max(range(4), key=lambda a: (roc_auc_score(y[split == "select"], ones[a]["select"]), -a))
            arms = {"A1": ones[tau], "B4": probe(np.concatenate([z[a] for a in (3, 2, 1, 0)], 1), y, split, cl, k),
                    "C1": probe(cache[CONV.format(s)][0][0], y, split, cl, k)}
            zt = cache[TSAE.format(s)][0]
            tones = {a: probe(zt[a], y, split, cl, k) for a in range(4)}
            ttau = max(range(4), key=lambda a: (roc_auc_score(y[split == "select"], tones[a]["select"]), -a))
            arms["T1"], arms["T4"] = tones[ttau], probe(np.concatenate([zt[a] for a in (3, 2, 1, 0)], 1), y, split, cl, k)
            for a, p in arms.items():
                scores[a, k, s] = p["test"]
                act = {"A1": lambda: cache[BT.format(s)][0][tau], "B4": lambda: np.concatenate([z[b] for b in range(4)], 1), "C1": lambda: cache[CONV.format(s)][0][0],
                       "T1": lambda: zt[ttau], "T4": lambda: np.concatenate([zt[b] for b in range(4)], 1)}[a]
                p["active"] = float((act() != 0).sum(1).mean())
                out["probes"][f"{a} k={k} seed={s}"] = {"test_auroc": roc_auc_score(y[test], p["test"]), "C": p["C"], "features": p["features"], "active_codes": p["active"],
                                                        **({"tau": tau} if a == "A1" else {"tau": ttau} if a == "T1" else {})}
        for name, run in (("order", ORDER), ("shuffled", SHUF)):
            scores[name, k, 0] = probe(cache[run][0][0], y, split, cl, k)["test"]
            out["probes"][f"{name} k={k}"] = {"test_auroc": roc_auc_score(y[test], scores[name, k, 0])}

    yt, clt = y[test], cl[test]
    units, inv = np.unique(clt, return_inverse=True)
    rng = np.random.default_rng(42)
    W = np.concatenate([np.ones((1, len(yt))), rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=B)[:, inv]])
    auc = {key: weighted_aucs(v, yt, W) for key, v in scores.items()}      # row 0 = the full test split

    def summarise(d):
        point, boot = float(d[0]), d[1:]
        boot = boot[np.isfinite(boot)]
        p = min(1.0, 2 * min((np.sum(boot <= 0) + 1) / (len(boot) + 1), (np.sum(boot >= 0) + 1) / (len(boot) + 1)))
        return {"diff": point, "ci": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))], "p": float(p)}

    comps = []
    for k in KS:
        for name, other in (("C1-A1", "A1"), ("C1-B4", "B4"), ("C1-T1", "T1"), ("C1-T4", "T4")):
            per = [auc["C1", k, s] - auc[other, k, s] for s in SEEDS]
            comps.append({"k": k, "comparison": name, "per_seed": [float(d[0]) for d in per], **summarise(np.mean(per, 0))})
    for c, q in zip(comps, bh([c["p"] for c in comps])):
        c["bh_p"] = float(q)
        win = c["diff"] >= 0.03 and min(c["per_seed"]) > 0 and q < 0.05
        if c["comparison"] in ("C1-A1", "C1-T1"):
            c["verdict"] = "Conv beats one token" if win else "no advantage shown"
        else:
            c["verdict"] = "Conv beats four tokens" if win else "Conv matches four tokens" if c["ci"][0] > -0.01 else "no advantage shown"
    out["comparisons"] = comps
    out["order_control"] = [{"k": k, **summarise(auc["order", k, 0] - auc["shuffled", k, 0])} for k in KS]
    out["test_scores"] = {f"{a} k={k} seed={s}": [round(float(v), 6) for v in sc] for (a, k, s), sc in scores.items()}
    out["test_y"], out["test_doc"] = yt.tolist(), clt.tolist()
    json.dump(out, open(out_path, "w"))
    for c in comps:
        print(c, flush=True)
    print("order control", out["order_control"])


if __name__ == "__main__":
    main()
