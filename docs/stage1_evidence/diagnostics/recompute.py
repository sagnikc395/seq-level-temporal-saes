"""Independent recompute of Stage 1 G and S from the SAVED test outputs. AUDIT ONLY (no new decision may depend on it).
Does NOT import gap.py / probes.py. Own AUROC (rank based), own cluster bootstrap (own seed), compared with gap.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")  # directory holding the results_pipeline* run folders
def auroc(y, s):
    r = rankdata(s); n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def stat(beh, y, S, tau):
    """Return dict of statistics given score dict S[layer][probe] already indexed to this resample."""
    def D(layer):
        w = auroc(y, S[layer]["window_untied_K_4"])
        best = max(auroc(y, S[layer][f"single_tau_{tau[layer]}"]), auroc(y, S[layer]["control_K_4"]))
        return w - best
    d8 = D("L8")
    G = d8 - D("L0") if beh == "entities" else d8
    Sx = auroc(y, S["L8"]["window_untied_K_4"]) - auroc(y, S["L8"]["window_tied_K_4"])
    return {"G": G, "D8": d8, "S": Sx}

def run(pipe, beh, B=10000, seed=987654321):
    d = "B" if pipe == "B" else "A"
    m = json.load(open(ROOT / f"diagnostics/test_outputs/{d}_{beh}/test_metadata.json"))
    gdir = ROOT / ("results_pipelineB_v1_20261109_dd/s1-gap-v1_20261109_dd" if pipe == "B" else "results_pipelineA_v1_20261109/s1-gap-v1_20261109")
    g = json.load(open(gdir / "gap.json"))["behaviors"][beh]
    y = np.array(m["y"]); cl = np.array(m["cluster"]); tau = m["tau_star"]
    sc = {L: {k: np.array(v, float) for k, v in m["scores"][L].items()} for L in ("L8", "L0")}
    pt = stat(beh, y, sc, tau)
    # cross-check own AUROC against sklearn
    chk = max(abs(auroc(y, sc["L8"][k]) - roc_auc_score(y, sc["L8"][k])) for k in sc["L8"])
    rng = np.random.default_rng(seed)
    uc = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in uc}
    G, Sx, skipped = [], [], 0
    for _ in range(B):
        draw = rng.choice(uc, size=len(uc), replace=True)
        ii = np.concatenate([idx[c] for c in draw]); yb = y[ii]
        if yb.sum() in (0, len(yb)): skipped += 1; continue
        Sb = {L: {k: v[ii] for k, v in sc[L].items() if k in ("window_untied_K_4","window_tied_K_4","control_K_4",f"single_tau_{tau[L]}")} for L in ("L8","L0")}
        s = stat(beh, yb, Sb, tau); G.append(s["G"]); Sx.append(s["S"])
    G = np.array(G); Sx = np.array(Sx)
    gG = g["primary_gap_G"]; gS = g["secondary_gap_S"]
    ci = np.percentile(G, [2.5, 97.5]); cis = np.percentile(Sx, [2.5, 97.5])
    out = {
      "pipe": pipe, "beh": beh, "n": len(y), "clusters": len(uc), "tau*": {k: tau[k] for k in ("L8","L0")},
      "G_mine": round(pt["G"], 4), "G_gap.json": round(gG["point_estimate"], 4), "G_point_diff": float(abs(pt["G"] - gG["point_estimate"])),
      "G_CI_mine": [round(ci[0], 4), round(ci[1], 4)], "G_CI_gap.json": [round(gG["ci_2_5"], 4), round(gG["ci_97_5"], 4)],
      "S_mine": round(pt["Sx" if False else "S"], 4), "S_gap.json": round(gS["point_estimate"], 4), "S_CI_mine": [round(cis[0],4), round(cis[1],4)],
      "own_vs_sklearn_auroc_max_diff": float(chk), "skipped": skipped,
    }
    L8 = {k: round(auroc(y, v), 4) for k, v in sc["L8"].items() if k.startswith(("single_tau_3","single_tau_0","control_K_4","window_untied_K_4","window_tied_K_4"))}
    out["L8_test_auroc_selected"] = L8
    best_is = "control" if auroc(y, sc["L8"]["control_K_4"]) > auroc(y, sc["L8"][f"single_tau_{tau['L8']}"]) else "single"
    out["max(single@tau*, control_K_4) binds with"] = best_is
    C = m["chosen_C"]
    out["chosen_C L8"] = {k: C["L8"][k] for k in ("single_tau_0","single_tau_3","window_untied_K_4","window_tied_K_4","control_K_4") if k in C["L8"]}
    out["chosen_C L0 (all singles)"] = sorted(set(C["L0"][k] for k in C["L0"] if k.startswith("single")))
    out["n_L8_probes_at_edge"] = sum(bool(v) for v in m["c_at_edge"]["L8"].values())
    out["n_L0_probes_at_edge"] = sum(bool(v) for v in m["c_at_edge"]["L0"].values())
    return out

if __name__ == "__main__":
    for pipe in ("B", "A"):
        for beh in ("structural", "entities", "langswitch"):
            r = run(pipe, beh)
            print(json.dumps(r, default=str)); sys.stdout.flush()
