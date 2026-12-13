"""Exploratory: score ce_diag's saved token ids on a second machine (Mac CPU), locate the deduped model's loss bursts, and look at hidden_states[9] there.  Read-only."""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ids = torch.tensor(json.load(open("ce_diag.json"))["token_ids"])
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
res = {}
for m in ("EleutherAI/pythia-160m", "EleutherAI/pythia-160m-deduped"):
    lm = AutoModelForCausalLM.from_pretrained(m, dtype=torch.float32).eval()
    with torch.no_grad():
        o = lm(ids, output_hidden_states=True)
    lp = o.logits[:, :-1].log_softmax(-1)
    res[m] = (-lp.gather(2, ids[:, 1:, None]).squeeze(-1), o.hidden_states[9].norm(dim=-1), o.logits[:, :-1].argmax(-1))
    print(m.split("/")[1], "per window CE", [round(float(v), 3) for v in res[m][0].mean(1)])
(nd, ndn, _), (dd, ddn, ddtop) = res.values()
bad = (dd - nd) > 5
print("positions with dd - nd > 5 nats:", int(bad.sum()), "of", bad.numel(), "| mean gap", round(float((dd - nd).mean()), 3), "| mean gap without them", round(float((dd - nd)[~bad].mean()), 3))
for w in range(4):
    p = bad[w].nonzero().flatten().tolist()
    if p:
        a = p[0]
        print(f"window {w}: {len(p)} bad positions, first at {a}, last at {p[-1]}; EOS at", (ids[w] == tok.eos_token_id).nonzero().flatten().tolist())
        print("   text before and at first bad target:", repr(tok.decode(ids[w, max(0, a - 12):a + 1].tolist())), "-> next", repr(tok.decode([int(ids[w, a + 1])])), "| dd predicts", repr(tok.decode([int(ddtop[w, a])])))
for w in (4, 5, 6, 7):
    print(f"window {w}: {int(bad[w].sum())} bad positions; EOS at", (ids[w] == tok.eos_token_id).nonzero().flatten().tolist())
for name, n in (("nd", ndn), ("dd", ddn)):
    x = n[:, 1:]
    print(f"{name} hidden_states[9] norm, position 0 dropped: median {float(x.median()):.1f}  p99 {float(x.quantile(.99)):.1f}  max {float(x.max()):.1f}")
print("dd norm at bad vs other positions:", round(float(ddn[:, :-1][bad].mean()), 1), round(float(ddn[:, :-1][~bad][:].mean()), 1), "| nd at the same positions:", round(float(ndn[:, :-1][bad].mean()), 1), round(float(ndn[:, :-1][~bad].mean()), 1))

print("\n--- end-of-document token")
eos = tok.eos_token_id
tgt = ids[:, 1:] == eos
for name, (l, n, _) in zip(("nd", "dd"), res.values()):
    print(f"{name}: mean loss when the next token is EOS ({int(tgt.sum())} places) {float(l[tgt].mean()):.1f} nats; mean loss everywhere else {float(l[~tgt].mean()):.3f}")
    inp = ids == eos; after = torch.zeros_like(inp)
    for k in range(1, 9):
        after[:, k:] |= inp[:, :-k]
    other = ~(inp | after); other[:, 0] = False
    print(f"    hidden_states[9] norm: at EOS {float(n[inp].mean()):.1f} | 1-8 tokens after EOS {float(n[after & ~inp].mean()):.1f} | elsewhere {float(n[other].mean()):.1f}")

print("\n--- share of hook-9 variance at EOS positions (position 0 of each window dropped, as in training)")
for name, m in (("nd", "EleutherAI/pythia-160m"), ("dd", "EleutherAI/pythia-160m-deduped")):
    lm = AutoModelForCausalLM.from_pretrained(m, dtype=torch.float32).eval()
    with torch.no_grad():
        h = lm(ids, output_hidden_states=True).hidden_states[9][:, 1:]
    q = (h - h.mean(dim=(0, 1))).pow(2).sum(-1)
    inp = ids[:, 1:] == eos
    print(f"{name}: {int(inp.sum())} of {inp.numel()} positions are EOS; they hold {100 * float(q[inp].sum() / q.sum()):.1f}% of the total variance")
