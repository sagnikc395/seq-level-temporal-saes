"""POST HOC (written after steer5 was read): seed 1 without its one extreme feature. Decides nothing."""
import ast, numpy as np
t = ast.parse(open("steer5/steer5.py").read()); R = np.load("steer5/steer5-s1.json.raw.npz")
keep = [n for n in t.body if (isinstance(n, ast.FunctionDef) and n.name in ("budget", "scores", "analyse", "bh"))
        or (isinstance(n, ast.Assign) and any(getattr(x, "id", "") in {"GS", "LEVELS", "ONE_DIRECTION", "ALL_ARMS"} for x in ast.walk(n.targets[0])))]
ns = {"np": np, "ARMS": tuple(str(a) for a in R["arms"][:5])}; exec(compile(ast.Module(keep, []), "s", "exec"), ns)
ok = R["motifs"] != 475; assert ok.sum() == 199
res = {k: R[k][ok] for k in ("ordered", "fluency")}
point, comps, v = ns["analyse"](res, np.random.default_rng(42).integers(0, 199, (10000, 199)))
for c in comps:
    print(f"{c['vs']:18s} {c['diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] {'above' if v['above'][c['vs']] else 'not above'}")
