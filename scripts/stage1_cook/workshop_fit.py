"""Narrow fit driver for the workshop replication: loader -> RecordBatch -> probes.run_probe_sweep, FIT/SELECT only, never score_test.

Parity use (run before any fresh data): with the rehearsal settings (--tau-max 7 --k 2,4,6,8 --samedoc) on the archived hook-9 activations it must print the
same coef_sha256 as scripts/stage1_cook/rehearsal.py (job 3799: ca34a1351991c2173beba8c65e0c8bd459ea5ebc073c91f6f9998b134f3ff190).
Must fail: a different --seed prints a different digest.  Prints no AUROC.
Usage: python workshop_fit.py --behavior structural --data-file F --acts-dir D [--hook 9] [--seed 42] [--tau-max 7] [--k 2,4,6,8] [--samedoc]
"""
import argparse, hashlib, os, time
from pathlib import Path
import numpy as np
from stsae.measure import probes, run_behavior as rb
from stsae.measure.features import RecordBatch

ap = argparse.ArgumentParser()
ap.add_argument("--behavior", default="structural"); ap.add_argument("--data-file", required=True); ap.add_argument("--acts-dir", required=True)
ap.add_argument("--hook", type=int, default=9); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--tau-max", type=int, default=7)
ap.add_argument("--k", default="2,4,6,8"); ap.add_argument("--samedoc", action="store_true")
a = ap.parse_args()
assert os.environ.get("OMP_NUM_THREADS") == "1", "BLAS threads must be 1"
res = rb.load_behavior_dataset(behavior=a.behavior, input_file=Path(a.data_file), check_documented_counts=False)
t, y, split, cluster, pair, rkey, excl, meta = res
H = np.load(Path(a.acts_dir) / f"hs{a.hook}.npy", mmap_mode="r")
if len(res.kept_indices) < H.shape[0]:
    H = H[res.kept_indices]
H = np.ascontiguousarray(H)
batch = RecordBatch(H=H, t=t, y=y, split=split, cluster=cluster, pair=pair, record_key=rkey, exclude=excl, meta=meta)
t1 = time.time()
sw = probes.run_probe_sweep(batch=batch, seed=a.seed, tau_max=a.tau_max, k_values=tuple(int(x) for x in a.k.split(",")), include_samedoc=a.samedoc)
h = hashlib.sha256()
for name, p in sw.probes.items():
    h.update(name.encode()); h.update(np.ascontiguousarray(p.model.coef_).tobytes()); h.update(repr(p.best_C).encode())
print(f"hook={a.hook} seed={a.seed} probes={len(sw.probes)} seconds={time.time()-t1:.0f}", flush=True)
print(f"coef_sha256={h.hexdigest()}", flush=True)
for name, p in sw.probes.items():
    print(f"probe={name} best_C={p.best_C} tau_star={getattr(p, 'tau_star', None)}", flush=True)
