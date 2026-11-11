"""Rehearsal (Opus plan 2026-11-11): the FULL final sweep config on one behavior, NEVER calling score_test.
Fits 4 hooks x (tau 0..7, K 2/4/6/8, tied/untied/control/samedoc) on FIT/SELECT only. Prints wall time per hook
and a sha256 of all fitted coef bytes. Prints NO AUROC. Usage: python rehearsal.py --behavior B --acts-dir D
"""
import argparse, hashlib, os, time
from pathlib import Path
import numpy as np
from stsae.measure import probes, run_behavior as rb
from stsae.measure.features import RecordBatch

ap = argparse.ArgumentParser(); ap.add_argument("--behavior", required=True); ap.add_argument("--acts-dir", required=True)
ap.add_argument("--hooks", default="9,0,4,11"); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
assert os.environ.get("OMP_NUM_THREADS") == "1", "BLAS threads must be 1"
root = Path(rb.__file__).resolve().parents[3]
res = rb.load_behavior_dataset(behavior=a.behavior, input_file=root/"data"/"behaviors"/rb.DEFAULT_BEHAVIOR_FILENAMES[a.behavior], check_documented_counts=False)
t, y, split, cluster, pair, rkey, excl, meta = res
h = hashlib.sha256(); T0 = time.time()
for hook in [int(x) for x in a.hooks.split(",")]:
    H = np.load(Path(a.acts_dir)/f"hs{hook}.npy", mmap_mode="r")
    if len(res.kept_indices) < H.shape[0]: H = H[res.kept_indices]
    H = np.ascontiguousarray(H)
    batch = RecordBatch(H=H, t=t, y=y, split=split, cluster=cluster, pair=pair, record_key=rkey, exclude=excl, meta=meta)
    t1 = time.time()
    sw = probes.run_probe_sweep(batch=batch, seed=a.seed, tau_max=7, k_values=(2,4,6,8), include_samedoc=True)
    for name, p in sw.probes.items(): h.update(name.encode()); h.update(np.ascontiguousarray(p.model.coef_).tobytes()); h.update(repr(p.best_C).encode())
    print(f"hook={hook} probes={len(sw.probes)} seconds={time.time()-t1:.0f}", flush=True)
print(f"behavior={a.behavior} total_seconds={time.time()-T0:.0f} coef_sha256={h.hexdigest()}", flush=True)
