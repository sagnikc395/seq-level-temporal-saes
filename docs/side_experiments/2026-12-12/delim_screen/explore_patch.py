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
class _A: out=None
a=_A()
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



import json
out = {}
for d in DS:
    pairs = [build(d, i) for i in range(N_DEV)]
    S = {"end_only": [], "o1_o3": [], "o1_o2": [], "window": [], "span": []}; Ls, Lqs = [], []
    for pr in pairs:
        base = {c: run(pr[c]["ids"], c) for c in "AB"}
        for c, o in (("A", "B"), ("B", "A")):
            ids, f1, o1, end = pr[c]["ids"], pr[c]["f1"], pr[c]["o1"], pr[c]["end"]
            sets = {"end_only": [end], "o1_o3": [o1, o1 + 1, o1 + 2], "o1_o2": [o1, o1 + 1], "window": list(range(f1, f1 + 4)), "span": list(range(o1, end + 1))}
            Ls.append(base[c][0]); Lqs.append(base[o][0])
            for k, P in sets.items(): S[k].append(run(ids, c, (P, base[o][1][P]))[0])
    L, Lq = np.array(Ls), np.array(Lqs); den = float((L + Lq).sum())
    out[d] = {k: float((L - np.array(v)).sum() / den) for k, v in S.items()}
    print("d", d, {k: round(v, 4) for k, v in out[d].items()}, flush=True)
json.dump(out, open("explore_patch_result.json", "w"), indent=1)
