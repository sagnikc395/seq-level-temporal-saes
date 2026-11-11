"""Step 0 timing (Opus plan 2026-11-11): time single(tau=0) and untied window K=8 on one hook of one behavior.
FIT split only. Prints wall time, n_iter, best_C, converged. Prints NO AUROC. Never calls score_test.
Usage: python scripts/stage1_cook/time_probe.py --behavior structural --acts-dir <dir> --hook 9
Run with OMP/OPENBLAS/MKL threads = 1.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
from stsae.measure import probes, run_behavior as rb
from stsae.measure.features import RecordBatch

ap = argparse.ArgumentParser()
ap.add_argument("--behavior", required=True)
ap.add_argument("--acts-dir", required=True)
ap.add_argument("--hook", type=int, default=9)
ap.add_argument("--ks", default="8")
a = ap.parse_args()
root = Path(rb.__file__).resolve().parents[3]
data_path = root / "data" / "behaviors" / rb.DEFAULT_BEHAVIOR_FILENAMES[a.behavior]
res = rb.load_behavior_dataset(behavior=a.behavior, input_file=data_path, check_documented_counts=False)
t, y, split, cluster, pair, rkey, excl, meta = res
H = np.load(Path(a.acts_dir) / f"hs{a.hook}.npy", mmap_mode="r")
if len(res.kept_indices) < H.shape[0]:
    H = H[res.kept_indices]
H = np.ascontiguousarray(H)  # into RAM
batch = RecordBatch(H=H, t=t, y=y, split=split, cluster=cluster, pair=pair, record_key=rkey, exclude=excl, meta=meta)
print("threads env", {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}, flush=True)
def show(name, fn):
    t0 = time.time(); p = fn(); dt = time.time() - t0
    print(json.dumps({"probe": name, "seconds": round(dt, 1), "n_iter": int(p.n_iter), "best_C": float(p.best_C), "converged": bool(p.converged)}), flush=True)
show("single_tau_0", lambda: probes.train_single(batch, tau=0, seed=42))
for k in [int(x) for x in a.ks.split(",")]:
    show(f"window_untied_K_{k}", lambda: probes.train_window(batch, K=k, tied=False, seed=42))
