"""The single test read for the workshop replication (docs/workshop_analysis_freeze_draft.md).  Fits on fit/select exactly as workshop_fit.py does
(hook 9, seed 42, tau 0..3, K = 4, no samedoc), then calls probes.score_test once.  score_test creates runs/<run_id>/TEST_READ atomically and refuses a
second read for the same run id; its test_metadata.json holds every reader's per-record test score for workshop_paired.py.
Guard: refuses to run unless CONFIRM_TEST_READ equals the first 12 hex characters of the data file's sha256 (set only after the freeze note is approved).
Usage: CONFIRM_TEST_READ=<sha12> python workshop_score.py --data-file F --acts-dir D --run-id workshop-structural-fresh-v1
"""
import argparse, hashlib, os, sys
from pathlib import Path
import numpy as np
from stsae.measure import probes, run_behavior as rb
from stsae.measure.features import RecordBatch

ap = argparse.ArgumentParser()
ap.add_argument("--data-file", required=True); ap.add_argument("--acts-dir", required=True); ap.add_argument("--run-id", required=True)
ap.add_argument("--freeze-note", required=True, help="the approved freeze note; its sha256 is recorded with the read")
ap.add_argument("--hook", type=int, default=9); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
assert os.environ.get("OMP_NUM_THREADS") == "1", "BLAS threads must be 1"
sha = hashlib.sha256(Path(a.data_file).read_bytes()).hexdigest()
if os.environ.get("CONFIRM_TEST_READ") != sha[:12]:
    sys.exit("refusing the test read: CONFIRM_TEST_READ must equal the first 12 hex characters of the data file's sha256 (set only after the freeze note is approved)")
res = rb.load_behavior_dataset(behavior="structural", input_file=Path(a.data_file), check_documented_counts=False)
t, y, split, cluster, pair, rkey, excl, meta = res
H = np.load(Path(a.acts_dir) / f"hs{a.hook}.npy", mmap_mode="r")
if len(res.kept_indices) < H.shape[0]:
    H = H[res.kept_indices]
H = np.ascontiguousarray(H)
batch = RecordBatch(H=H, t=t, y=y, split=split, cluster=cluster, pair=pair, record_key=rkey, exclude=excl, meta=meta)
sw = probes.run_probe_sweep(batch=batch, seed=a.seed, tau_max=3, k_values=(4,), include_samedoc=False)
out = probes.score_test(a.run_id, {"hook9": sw})
import json
from stsae.measure.probes import find_repo_root
note_sha = hashlib.sha256(Path(a.freeze_note).read_bytes()).hexdigest()
prov = {"run_id": a.run_id, "data_file": a.data_file, "data_sha256": sha, "freeze_note": a.freeze_note, "freeze_note_sha256": note_sha,
        "model_name": os.environ.get("MODEL_B_NAME"), "model_revision": os.environ.get("MODEL_B_REV"), "hook": a.hook, "seed": a.seed,
        "stsae_file": probes.__file__, "ledger_dir": str(find_repo_root() / "runs" / a.run_id)}
(find_repo_root() / "runs" / a.run_id / "workshop_provenance.json").write_text(json.dumps(prov, indent=1))
print(f"TEST_READ done run_id={a.run_id} data_sha256={sha} tau_star={sw.tau_star} freeze_note_sha256={note_sha}", flush=True)
