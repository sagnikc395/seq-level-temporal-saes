"""Delimiter-order dev screen, rule v2 (RULE_v2.md, frozen before scoring).  CPU, cached model, offline.
python screen.py --out dev_result.json   (G0 on all 1000 pairs per d; G1-G3 on dev pairs 0..399 only)"""
import argparse, hashlib, json, os, random
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME, REV = "EleutherAI/pythia-160m-deduped", "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"
HOOK, SEED, N_PAIRS, N_DEV, DS = 9, 20261212, 1000, 400, (0, 8, 24)
WORDS = "time people water number house world school state city group music story money night power light paper table river stone green small large quick order field plant dream chair glass horse bread cloud earth sound space young north south".split()
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False); torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(NAME, revision=REV)
lm = AutoModelForCausalLM.from_pretrained(NAME, revision=REV, torch_dtype=torch.float32).eval()
sid = lambda s: (lambda e: e[0] if len(e) == 1 else None)(tok.encode(s))
WID = [w for w in WORDS if sid(" " + w) is not None]
D = {c: sid(" " + c) for c in "([{}])"}
assert all(v is not None for v in D.values()), D
FIRST = sid("The")
OPEN = {"A": [D["("], D["["], D["{"]], "B": [D["["], D["("], D["{"]]}
TEXT = {"A": " ( [ {", "B": " [ ( {"}
CORRECT = {"A": (D["]"], D[")"]), "B": (D[")"], D["]"])}          # (correct, wrong) next token after the final }


def build(d, i):
    rng = random.Random(f"{SEED}-{d}-{i}")
    p = 1 + (i % 8)
    pre = [FIRST] + [sid(" " + rng.choice(WID)) for _ in range(p - 1)]
    pre_txt = "The" + "".join(" " + tok.decode([t]).strip() for t in pre[1:])
    fill = [rng.choice(WID) for _ in range(d + 4)]
    out = {}
    for c in "AB":
        ids = pre + OPEN[c] + [sid(" " + w) for w in fill] + [D["}"]]
        txt = pre_txt + TEXT[c] + "".join(" " + w for w in fill) + " }"
        o1 = len(pre)
        out[c] = {"ids": ids, "text": txt, "o1": o1, "f1": o1 + 3 + d, "end": len(ids) - 1}
    return out


layer = lm.gpt_neox.layers[HOOK]
state = {"patch": None}
def pre_hook(mod, args, kwargs):
    if state["patch"] is not None:
        pos, val = state["patch"]
        h = (args[0] if args else kwargs["hidden_states"]).clone(); h[:, pos, :] = val
        return ((h,) + tuple(args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": h})
layer.register_forward_pre_hook(pre_hook, with_kwargs=True)

def run(ids, cond, patch=None):
    """-> (score = log p(correct) - log p(wrong) for the next token, hook-9 activations [T,768])"""
    state["patch"] = patch
    o = lm(torch.tensor([ids]), output_hidden_states=True)
    state["patch"] = None
    lp = torch.log_softmax(o.logits[0, -1], -1); c, w = CORRECT[cond]
    return float(lp[c] - lp[w]), o.hidden_states[HOOK][0].clone()


def run_d(d):
    pairs = [build(d, i) for i in range(N_PAIRS)]
    errs = []
    for i, pr in enumerate(pairs):
        A, B = pr["A"], pr["B"]
        if len(A["ids"]) != len(B["ids"]): errs.append((i, "length")); continue
        diff = [k for k in range(len(A["ids"])) if A["ids"][k] != B["ids"][k]]
        if diff != [A["o1"], A["o1"] + 1]: errs.append((i, f"diff at {diff}"))
        for c in "AB":
            if tok.encode(pr[c]["text"]) != pr[c]["ids"]: errs.append((i, f"retokenize {c}"))
    g0 = {"pass": not errs, "n_pairs": N_PAIRS, "errors": errs[:5]}
    rows = []
    for i in range(N_DEV):
        pr = pairs[i]; base = {c: run(pr[c]["ids"], c) for c in "AB"}
        for c, o in (("A", "B"), ("B", "A")):
            ids, f1, o1, end = pr[c]["ids"], pr[c]["f1"], pr[c]["o1"], pr[c]["end"]
            W, S, acts_o, acts_c = list(range(f1, f1 + 4)), list(range(o1, end + 1)), base[o][1], base[c][1]
            sgn = lambda s: s                                     # patched scores are in p's orientation already
            rows.append({"pair": i, "cond": c, "L": base[c][0], "Lq": base[o][0],
                         "Lw": run(ids, c, (W, acts_o[W]))[0], "Ls": run(ids, c, (S, acts_o[S]))[0],
                         "self": run(ids, c, (W, acts_c[W]))[0] - base[c][0], "feat": acts_c[f1: f1 + 4].numpy()})
    y = np.array([0 if r["cond"] == "A" else 1 for r in rows]); grp = np.array([r["pair"] for r in rows])
    L, Lq = np.array([r["L"] for r in rows]), np.array([r["Lq"] for r in rows])
    Lw, Ls = np.array([r["Lw"] for r in rows]), np.array([r["Ls"] for r in rows])
    ok = (L > 0) & (Lq > 0)
    g1 = {"acc_A": float((L[y == 0] > 0).mean()), "acc_B": float((L[y == 1] > 0).mean()), "mean_L_A": float(L[y == 0].mean()), "mean_L_B": float(L[y == 1].mean())}
    g1["pass"] = bool(min(g1["acc_A"], g1["acc_B"]) >= 0.75 and g1["mean_L_A"] > 0 and g1["mean_L_B"] > 0)
    den = float((L + Lq).sum())
    g3 = {"F_window": float((L - Lw).sum() / den), "F_span": float((L - Ls).sum() / den),
          "median_per_prompt_F_window": float(np.median(((L - Lw) / (L + Lq))[ok])) if ok.any() else None,
          "n_ok_rows": int(ok.sum()), "self_patch_max_abs": float(np.abs([r["self"] for r in rows]).max())}
    g3["pass"] = bool(g3["F_window"] >= 0.25 and abs(g3["F_span"] - 1) <= 0.01 and g3["self_patch_max_abs"] < 1e-4)
    X = np.stack([r["feat"] for r in rows]); folds = list(GroupKFold(5).split(X, y, grp))
    def cv(F):
        s = np.zeros(len(y))
        for tr, te in folds:
            sc = StandardScaler().fit(F[tr]); m = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(F[tr]), y[tr])
            s[te] = m.decision_function(sc.transform(F[te]))
        return s
    a_single = [roc_auc_score(y, cv(X[:, t])) for t in range(4)]; best = int(np.argmax(a_single)); a1 = a_single[best]
    sw = cv(X.reshape(len(y), -1)); aw = roc_auc_score(y, sw)
    rng = np.random.default_rng(SEED + d); Xc = X.copy()
    for tr, te in folds:
        for r in te:
            for t in range(4):
                if t != best: Xc[r, t] = X[rng.choice([k for k in te if grp[k] != grp[r]]), t]
    sc_ = cv(Xc.reshape(len(y), -1)); ac = roc_auc_score(y, sc_)
    pid = np.unique(grp); idx = {p: np.where(grp == p)[0] for p in pid}; boots = []
    for _ in range(1000):
        ii = np.concatenate([idx[p] for p in rng.choice(pid, len(pid))])
        boots.append(roc_auc_score(y[ii], sw[ii]) - roc_auc_score(y[ii], sc_[ii]))
    g2 = {"auc_single": a_single, "best_pos": best + 1, "a1": a1, "aw": aw, "ac": ac, "G": aw - ac, "G_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    g2["pass"] = bool(0.65 <= a1 < 0.97 and g2["G"] >= 0.03 and g2["G_ci"][0] > 0)
    res = {"d": d, "G0": g0, "G1": g1, "G2": g2, "G3": g3, "eligible": bool(g0["pass"] and g1["pass"] and g2["pass"] and g3["pass"])}
    print(json.dumps(res), flush=True)
    return res


results = [run_d(d) for d in DS]
sel = next((r["d"] for r in results if r["eligible"]), None)
out = {"rule_sha256": hashlib.sha256(open(os.path.join(HERE, "RULE_v2.md"), "rb").read()).hexdigest(), "model": NAME, "revision": REV, "hook": HOOK,
       "per_d": results, "selected_d": sel, "eligible": sel is not None}
open(a.out, "w").write(json.dumps(out, indent=1)); print("SELECTED d =", sel, flush=True)
