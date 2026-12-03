"""Build the AxBench negative-control dataset on COOK (text only; no activations).

Usage (the frozen v3 set, see axbench_build_v3.sbatch):
    python scripts/stage1_cook/axbench_build.py --root ~/corpora/axbench --out runs/axbench/v3/axbench_concept_v3.jsonl
Needs pandas and pyarrow (``read_parquet``) in the environment, and MODEL_B_NAME / MODEL_B_REV from env.sh (the tokenizer the builder counts length with).
``--root`` holds the parquet files of pyvene/axbench-concept500; ``--hf-commit`` is recorded in the audit, not checked against the files, so download at that commit.
The extractor reads data/behaviors/axbench_concept_v3.jsonl: copy the output there by hand and compare its sha256 with the audit's ``jsonl_sha256`` before extracting.
"""
import argparse, os
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer
from stsae.measure.behaviors import axbench_control as ax

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=20261129); ap.add_argument("--trunc-len", type=int, default=64)
ap.add_argument("--hf-commit", default="ad8a5d60c4616b599c24dd6689f05f696ec610f3")
a = ap.parse_args()
root = Path(a.root).expanduser()
df = pd.concat([pd.read_parquet(root / "2b/l10/train/data.parquet"), pd.read_parquet(root / "2b/l10/test/data.parquet")], ignore_index=True)
name, rev = os.environ["MODEL_B_NAME"], os.environ["MODEL_B_REV"]
tok = AutoTokenizer.from_pretrained(name, revision=rev)
audit = ax.build_dataset(df, a.out, tok, n_control=16, n_donor=16, trunc_len=a.trunc_len, seed=a.seed, hf_commit=a.hf_commit, tokenizer_id=f"{name}@{rev}")
keep = {k: audit[k] for k in ("records", "per_split", "length_auroc", "length_auroc_by_split", "excluded_concepts", "dropped_shorter_than_trunc", "instructions_in_more_than_one_split", "jsonl_sha256")}
print(keep)
print("control concepts:", {c: audit["concept_descriptions"][c] for c in audit["control_concepts"]})
print("donor concepts:", {c: audit["concept_descriptions"][c] for c in audit["donor_concepts"]})
