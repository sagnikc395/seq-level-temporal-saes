"""POST HOC (written after steer3 was read): best effect within a fluency budget, and each arm's peak. Decides nothing."""
import json, numpy as np
S = json.load(open("steer3/steer3.json")) if __import__("os").path.exists("steer3/steer3.json") else json.load(open("steer3.json"))
R = np.load("steer3/steer3.json.raw.npz" if __import__("os").path.exists("steer3/steer3.json.raw.npz") else "steer3.json.raw.npz")
g, arms = R["gs"], [str(a) for a in R["arms"]]
eff, cost = R["ordered"], R["fluency"]                  # [feature, arm, g]

def budget(e, c, level):
    """Best effect over all strengths (interpolated) whose cost is within the budget."""
    fine = np.linspace(0, g[-1], 1201)
    x, y = np.concatenate([[0], g]), np.concatenate([[0], e])
    cf = np.interp(fine, x, np.concatenate([[0], np.maximum.accumulate(c)]))
    return np.interp(fine, x, y)[cf <= level].max()

def stats(i):
    e, c = eff[i].mean(0), cost[i].mean(0)
    return np.array([[budget(e[a], c[a], .002), budget(e[a], c[a], .005), budget(e[a], c[a], np.inf)] for a in range(len(arms))])

rng = np.random.default_rng(42)
point = stats(np.arange(len(eff)))
boot = np.stack([stats(rng.integers(0, len(eff), len(eff))) for _ in range(2000)])
print("arm                 budget .002  budget .005  peak (any cost)")
for a, n in enumerate(arms):
    print(f"{n:18s}" + "".join(f"{v:12.3f}" for v in point[a]))
print("\ntrajectory minus arm (95% interval)")
for a, n in enumerate(arms[1:], 1):
    d = boot[:, 0] - boot[:, a]
    print(f"{n:18s}" + "".join(f"  {point[0, j] - point[a, j]:+.3f} [{np.quantile(d[:, j], .025):+.3f},{np.quantile(d[:, j], .975):+.3f}]" for j in range(3)))
