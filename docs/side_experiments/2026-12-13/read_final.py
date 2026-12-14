"""Reads of the last jobs under big4/RULE.md, lowk4096/RULE.md and passage/RULE.md.  python read_final.py RECHECK.json [PASSAGE.json]"""
import json, sys

R = json.load(open(sys.argv[1]))
RUN = "bt16k-diag-{}-s{}-b50M-nd"


def vals(label):
    rows = [R.get(RUN.format(label, s)) for s in (0, 1, 2)]
    if None in rows:
        print("MISSING", label, "seeds", [s for s in range(3) if rows[s] is None])
        return None
    assert not any(r["failed"] for r in rows), f"{label} did not reproduce"
    out = {"stored": [r["stored"]["fve"] for r in rows], "held": [r["other_text"]["fve_pooled"] for r in rows],
           "ce": [r["ce"]["all"]["recovered"] for r in rows], "live": [r["stored"]["alive"] for r in rows]}
    print(f"{label:30s}", {k: [round(x, 3) for x in v] for k, v in out.items()})
    return out


def diffs(a, b):
    return {m: [x - y for x, y in zip(a[m], b[m])] for m in ("stored", "held")}


print("== big4 (all three below BatchTopK by > .003 on both, or not)")
big, bt, small = vals("convK4-M16384-k20-dead1m"), vals("bt-k20-dead1m"), vals("convK4-k20-dead1m")
if big and bt:
    d = diffs(big, bt)
    print("big4 - BatchTopK", {m: [round(x, 3) for x in v] for m, v in d.items()})
    print("change from M=4096", {m: [round(x, 3) for x in v] for m, v in diffs(big, small).items()})
    print("VERDICT:", "width costs at equal kernel count" if all(x < -0.003 for v in d.values() for x in v)
          else "level or above on some seed or measure: not a Conv win (4x parameters)")

print("== lowk4096 (BatchTopK-4096 minus Conv, k=5)")
bt4, conv5 = vals("bt4096-k5-dead1m"), vals("convK4-dead1m")
if bt4 and conv5:
    for m, v in diffs(bt4, conv5).items():
        verdict = "atom count explains it" if all(x >= -0.003 for x in v) else "lead survives" if all(x < -0.003 for x in v) else "mixed"
        print(m, [round(x, 3) for x in v], "->", verdict)

if len(sys.argv) > 2:
    p = json.load(open(sys.argv[2]))
    print("== passage", "dry" if p["dry"] else "real", p["documents"])
    for name, t in p["tasks"].items():
        print(f"{name:18s} read={t['read']}", {a: round(sum(v) / 3, 3) for a, v in t["auc"]["S=5"].items()})
    for c in p["comparisons"]:
        print(f"{c['task']:18s} {c['comparison']:10s} diff {c['diff']:+.3f} ci [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] bh {c['bh_p']:.4f} "
              f"seeds {[round(x, 3) for x in c['per_seed']]} ahead={c['ahead']}")
    print("VERDICT:", p["verdict"], "| tasks read", p["n_read"])
