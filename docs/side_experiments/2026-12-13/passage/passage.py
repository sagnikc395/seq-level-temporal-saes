"""Passage-source probe, per RULE.md.  python passage.py PARQUET RESULTS_DIR OUT.json [--dry]
--dry: random dictionaries and shuffled labels, a code-path check only."""
import collections, hashlib, json, sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

LABELS = ["Pile-CC", "OpenWebText2", "PubMed Abstracts", "StackExchange", "Github"]
MODEL, REV, SCALE, HS = "EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46", 1.1172482264715626, 9
ARMS = {"bt": "bt16k-diag-bt-k20-dead1m-s{}-b50M-nd", "conv": "bt16k-diag-convK4-k20-dead1m-s{}-b50M-nd",
        "tsae": "bt16k-tsae-s{}-b50M", "big4": "bt16k-diag-convK4-M16384-k20-dead1m-s{}-b50M-nd"}
COMPS = [("conv", "bt"), ("big4", "bt"), ("conv", "tsae")]
SEEDS, SS, B = (0, 1, 2), (1, 5, 20), 2000
PQ_SHA = "a1a9475a8684ac8f1b17a36eccb2ec49c127edd7aae9beb2f240726972d93f31"


def weighted_aucs(score, y, W):
    """AUROC of one score vector under each row of weights W [B, n]; ties count one half. (As probe20.)"""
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


def oof(X, y, fold, S):
    """Held-out scores: features chosen, scaled and fitted on the other four folds."""
    score = np.zeros(len(y))
    for f in range(5):
        tr, te = fold != f, fold == f
        d = np.abs(X[tr][y[tr] == 1].mean(0) - X[tr][y[tr] == 0].mean(0))
        cols = np.argsort(-d, kind="stable")[:S]
        mu, sd = X[tr][:, cols].mean(0), X[tr][:, cols].std(0)
        sd[sd == 0] = 1
        clf = LogisticRegression(C=1.0, max_iter=5000).fit((X[tr][:, cols] - mu) / sd, y[tr])
        score[te] = clf.decision_function((X[te][:, cols] - mu) / sd)
    return score


def fold_auc(score, y, fold, W):
    """Mean over folds of the weighted AUROC, one value per row of W (row 0 = unweighted)."""
    return np.mean([weighted_aucs(score[fold == f], y[fold == f], W[:, fold == f]) for f in range(5)], 0)


def analyse(feats, label):
    """feats[arm][seed] = [n_docs, M]; label [n_docs] indexes LABELS."""
    n = len(label)
    rng = np.random.default_rng(0)
    fold = rng.permutation(n) % 5
    W = np.concatenate([np.ones((1, n)), np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=B)])
    out = {"tasks": {}, "comparisons": []}
    for t, name in enumerate(LABELS):
        y = (label == t).astype(int)
        aucs = {S: {a: np.stack([fold_auc(oof(feats[a][s], y, fold, S), y, fold, W) for s in SEEDS]) for a in feats} for S in SS}
        read = bool(aucs[5]["bt"][:, 0].mean() <= 0.98)
        out["tasks"][name] = {"read": read, "auc": {f"S={S}": {a: [round(float(v), 4) for v in aucs[S][a][:, 0]] for a in feats} for S in SS}}
        print(name, out["tasks"][name], flush=True)
        for a, b in COMPS:
            if not read or a not in feats or b not in feats:
                continue
            per = aucs[5][a] - aucs[5][b]
            d = per.mean(0)
            boot = d[1:][np.isfinite(d[1:])]
            p = min(1.0, 2 * min((np.sum(boot <= 0) + 1) / (len(boot) + 1), (np.sum(boot >= 0) + 1) / (len(boot) + 1)))
            out["comparisons"].append({"task": name, "comparison": f"{a}-{b}", "diff": float(d[0]), "per_seed": [float(v) for v in per[:, 0]],
                                       "ci": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))], "p": float(p)})
    if out["comparisons"]:
        for c, q in zip(out["comparisons"], bh([c["p"] for c in out["comparisons"]])):
            c["bh_p"] = float(q)
            c["ahead"] = bool(q < 0.05 and c["diff"] > 0.01 and min(c["per_seed"]) > 0)
    n_read = sum(v["read"] for v in out["tasks"].values())
    out["n_read"] = n_read
    out["verdict"] = {f"{a}-{b}": "not decidable at ceiling" if n_read < 3 else
                      "ahead on passage probing" if sum(c["ahead"] for c in out["comparisons"] if c["comparison"] == f"{a}-{b}") >= 3
                      else "no advantage shown" for a, b in COMPS if a in feats and b in feats}
    return out


def main():
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from stsae.eval.core import load_run
    from stsae.models import build_model

    dry = "--dry" in sys.argv
    parquet, results, out_path = [a for a in sys.argv[1:] if a != "--dry"]
    rows = pq.read_table(parquet).to_pylist()
    assert hashlib.sha256(Path(parquet).read_bytes()).hexdigest() == PQ_SHA, "not the frozen pile-10k file"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    long_enough = collections.Counter(r["meta"]["pile_set_name"] for r in rows if len(tok(r["text"][:20000])["input_ids"][:64]) >= 64)
    print("documents with >= 64 tokens, by set", long_enough.most_common(), flush=True)
    assert set(n for n, _ in long_enough.most_common(5)) == set(LABELS), "labels are not the five largest"
    order = np.random.default_rng(0).permutation(len(rows))
    docs, label, ids_of = [], [], []
    count = dict.fromkeys(LABELS, 0)
    for i in order:
        name = rows[i]["meta"]["pile_set_name"]
        if name not in count or count[name] >= (60 if dry else 400):
            continue
        ids = tok(rows[i]["text"][:20000])["input_ids"][:256]
        if len(ids) < 64:
            continue
        count[name] += 1; docs.append(ids); label.append(LABELS.index(name)); ids_of.append(int(i))
    print("documents", count, flush=True)
    label = np.array(label)
    if dry:
        label = np.random.default_rng(1).permutation(label)
    lengths = torch.tensor([len(d) for d in docs])
    ids = torch.zeros(len(docs), 256, dtype=torch.long)          # right padding: causal model and causal encoders never see it
    for r, d in enumerate(docs):
        ids[r, :len(d)] = torch.tensor(d)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.float32).to(device).eval()
    with torch.no_grad():
        H = torch.cat([lm(ids[i:i + 32].to(device), output_hidden_states=True).hidden_states[HS].cpu() for i in range(0, len(docs), 32)])
    del lm
    x = H[:, 1:] * SCALE                                         # x_s = c h_{s+1}, so a document of length l has l - 1 SAE positions
    valid = (torch.arange(255)[None] < (lengths - 1)[:, None]) & (torch.arange(255)[None] >= 14)

    def features(run):
        if dry:
            torch.manual_seed(int(hashlib.sha256(run.encode()).hexdigest()[:8], 16))
            conv = "conv" in run
            model = build_model("conv" if conv else "batchtopk", d_model=768, **({"kernel_width": 4, "n_atoms": 256, "k": 5} if conv else {"n_atoms": 512, "k": 20}))
            model.threshold.fill_(0.5); model = model.to(device).eval()
        else:
            model, _ = load_run(Path(results) / run, device)
        got, l0, n = [], 0.0, 0.0
        with torch.no_grad():
            for i in range(0, len(docs), 16):
                z = model.encode(x[i:i + 16].to(device), use_threshold=True)        # [B, M, L]
                m = valid[i:i + 16].to(device)[:, None].float()
                got.append(((z * m).sum(-1) / m.sum(-1)).cpu())
                l0 += float(((z != 0).float() * m).sum()); n += float(m.sum())
        print(run, "l0", round(l0 / n, 2), flush=True)
        return torch.cat(got).numpy().astype(np.float32), l0 / n

    feats, l0s = {}, {}
    for arm, pat in ARMS.items():
        if not all((Path(results) / pat.format(s) / "metrics.json").exists() for s in SEEDS):
            print("MISSING arm", arm, flush=True)
            assert arm == "big4", f"{arm} is required"
            continue
        got = [features(pat.format(s)) for s in SEEDS]
        feats[arm] = [g[0] for g in got]
        l0s[arm] = [g[1] for g in got]
    out = analyse(feats, label)
    out.update({"dry": dry, "documents": count, "doc_ids": ids_of, "l0": l0s})
    json.dump(out, open(out_path, "w"), indent=1)
    print(json.dumps({"n_read": out["n_read"], "verdict": out["verdict"]}))
    for c in out["comparisons"]:
        print(c)


if __name__ == "__main__":
    main()
