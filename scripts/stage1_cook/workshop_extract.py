"""Extract hooks 0 and 9 for the fresh workshop structural sample (float32, deduped Pythia).
The extraction CLI only accepts the archived dataset hash, so this calls extract_activations directly with the fresh file's own hash,
and writes a sidecar with the provenance the manifest does not record.  Never overwrites an existing run directory.
Usage: python workshop_extract.py --data-file runs/workshop/rep01/data/structural_v1.jsonl --out-dir runs/workshop/rep01/acts --run-id workshop-b
"""
import argparse, json, os, sys, time
from pathlib import Path
from stsae.measure import extract

ap = argparse.ArgumentParser()
ap.add_argument("--data-file", required=True); ap.add_argument("--out-dir", required=True); ap.add_argument("--run-id", required=True)
ap.add_argument("--audit", default=None, help="audit.json written by workshop_build.py (its jsonl_sha256 must match the data file)")
a = ap.parse_args()
data = Path(a.data_file)
sha = extract.compute_file_sha256(data)
audit = Path(a.audit) if a.audit else data.parent / "audit.json"
rec = json.loads(audit.read_text())
if rec["jsonl_sha256"] != sha or rec["errors"]:
    sys.exit(f"data file sha256 {sha} does not match a passing audit ({audit})")
run_dir = Path(a.out_dir) / a.run_id
if run_dir.exists():
    sys.exit(f"{run_dir} exists; never overwrite")
t0 = time.time()
res = extract.extract_activations(behavior="structural", hooks=[0, 9], run_id=a.run_id, out_dir=a.out_dir, batch_size=32, input_file=data,
                                  model_name=os.environ["MODEL_B_NAME"], model_revision=os.environ["MODEL_B_REV"], device="cuda", expected_sha256=sha)
side = {"data_file": str(data), "data_sha256": sha, "audit_seed": rec["seed"], "model_name": os.environ["MODEL_B_NAME"], "model_revision": os.environ["MODEL_B_REV"],
        "hooks": [0, 9], "dtype": "float32", "extract_seconds": round(time.time() - t0)}
(run_dir / "workshop_provenance.json").write_text(json.dumps(side, indent=1))
print(json.dumps(side, indent=1), flush=True)
