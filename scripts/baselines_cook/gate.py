"""CPU-only gate between the 50M run and the 150M/500M chains.  Exit 1 = do not spend GPU on the long runs."""
import json, math, sys, yaml
from pathlib import Path
cfg, run, results, status = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
m = json.loads((results / run / "metrics.json").read_text())
fails = []
c = yaml.safe_load((results / run / "config.yaml").read_text())
rev = {"nd": "50f5173d932e8e61f858120bcb800b97af589f46", "dd": "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"}[cfg.split("-")[0]]
name = {"nd": "EleutherAI/pythia-160m", "dd": "EleutherAI/pythia-160m-deduped"}[cfg.split("-")[0]]
want = {"data.layer": 9, "data.pin.model_name": name, "data.pin.model_revision": rev}
if cfg.endswith("conv"): want.update({"arm": "conv", "model.kernel_width": 4, "model.n_atoms": 4096, "model.k": 5, "model.causal": True})
else: want.update({"arm": "batchtopk", "model.kernel_width": 1, "model.n_atoms": 16384, "model.k": 20})
for key, v in want.items():
    got = c
    for part in key.split("."): got = got.get(part) if isinstance(got, dict) else None
    if got != v and not (key == "model.k" and cfg.endswith("conv") and abs(float(got) - 5) < 1e-6): fails.append(f"config {key}={got!r}, expected {v!r}")
for k in ("fve", "cos_sim", "loss_recovered", "ce_clean", "ce_recon", "measured_writes_mean", "trace_l0", "effective_l0", "frac_alive"):
    if k not in m or not isinstance(m[k], (int, float)) or not math.isfinite(m[k]):
        fails.append(f"{k} missing or not finite: {m.get(k)}")
if not fails:
    if not m["fve"] > 0.5: fails.append(f"fve {m['fve']:.4f} <= 0.5")
    if not 18 <= m["measured_writes_mean"] <= 22: fails.append(f"measured_writes_mean {m['measured_writes_mean']:.2f} outside [18,22]")
    if not 18 <= m["effective_l0"] <= 22: fails.append(f"effective_l0 {m['effective_l0']:.2f} outside [18,22]")
    if not m["frac_alive"] > 0.3: fails.append(f"frac_alive {m['frac_alive']:.3f} <= 0.3")
    if not m["loss_recovered"] > 0.5: fails.append(f"loss_recovered {m['loss_recovered']:.3f} <= 0.5")
    lo, hi = (4.5, 5.5) if cfg.endswith("conv") else (19.0, 21.0)
    if not lo <= m["trace_l0"] <= hi: fails.append(f"trace_l0 {m['trace_l0']:.2f} outside [{lo},{hi}]")
    if cfg.endswith("conv") and not m.get("motif_frac_onset", 1.0) <= 0.9: fails.append(f"motif_frac_onset {m.get('motif_frac_onset')} > 0.9 (K=4 collapsed to token-local)")
print({k: m.get(k) for k in ("fve", "loss_recovered", "measured_writes_mean", "trace_l0", "effective_l0", "frac_alive", "motif_frac_onset")})
if fails:
    (status / f"HALT.{cfg}").write_text("; ".join(fails)); print("GATE FAIL:", fails); sys.exit(1)
print("GATE PASS")
