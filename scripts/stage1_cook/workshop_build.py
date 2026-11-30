"""Fresh structural pairs for the workshop replication (PENDING.md, runbook "Fresh sample and freeze").

Wraps structural.build_dataset with (a) a local document iterator over a staged Pile shard and (b) an explicit blacklist that holds
the 2,000 source-document hashes of the archived structural_v1 sample plus the 6,000-hash blacklist.  Exits nonzero on any failed audit.
The archived data/behaviors/structural_v1.jsonl is never written to: output goes to --out-dir.
Usage: python workshop_build.py --shard ~/corpora/pile-unc/train/01.jsonl.zst --old-jsonl data/behaviors/structural_v1.jsonl \
         --old-hashes runs/workshop/rep01/excl/old_structural_doc_hashes.txt --blacklist runs/workshop/rep01/excl/blacklist_hashes.txt \
         --out-dir runs/workshop/rep01/data --seed 20261129
"""
import argparse, collections, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--shard", required=True); ap.add_argument("--old-jsonl", required=True); ap.add_argument("--old-hashes", required=True)
ap.add_argument("--blacklist", required=True); ap.add_argument("--out-dir", required=True); ap.add_argument("--seed", type=int, default=20261129)
ap.add_argument("--old-sha256", default="417363101f97dec255caadee35af9e07f65deb9c4322a0ef11fd5890b4bea4c1")
a = ap.parse_args()


def fail(msg):
    print(f"[workshop_build] FAIL: {msg}", flush=True); sys.exit(1)


out_dir = Path(a.out_dir)
if (out_dir / "structural_v1.jsonl").exists():
    fail(f"{out_dir}/structural_v1.jsonl already exists; use a new --out-dir (never overwrite)")
if Path(a.old_jsonl).resolve().parent == out_dir.resolve():
    fail("--out-dir is the archived data directory")

# 1. the exclusion lists are what we think they are
old_bytes = Path(a.old_jsonl).read_bytes()
if hashlib.sha256(old_bytes).hexdigest() != a.old_sha256:
    fail("archived structural_v1.jsonl sha256 does not match the recorded one")
old_ids = {json.loads(l)["doc_id"] for l in old_bytes.decode().splitlines() if l.strip()}
listed = {l.strip() for l in open(a.old_hashes) if l.strip()}
if old_ids != listed or len(listed) != 2000:
    fail(f"old hash list ({len(listed)}) != doc_ids of the archived jsonl ({len(old_ids)})")
bl = {l.strip() for l in open(a.blacklist) if l.strip()}
if len(bl) != 6000 or bl & old_ids:
    fail(f"blacklist has {len(bl)} hashes or overlaps the old sample")

# 2. tokenizer pinned to the deduped model (same vocabulary as the standard model)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ["MODEL_B_NAME"], revision=os.environ["MODEL_B_REV"])

# 3. local document iterator over the staged shard (zstd -dc stream; one JSON document per line)
def doc_iter():
    cmd = ["zstd", "-dc", a.shard] if shutil.which("zstd") else None
    if cmd is None:
        import zstandard, io
        with open(a.shard, "rb") as fh:
            for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
                yield json.loads(line)
        return
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1 << 20)
    for line in p.stdout:
        yield json.loads(line)
    p.stdout.close(); p.wait()

from stsae.measure.behaviors import structural
res = structural.build_dataset(tok=tok, seed=a.seed, output_dir=str(out_dir), blacklist_paths=[a.old_hashes, a.blacklist], doc_iter=doc_iter())

# 4. audit
recs = [json.loads(l) for l in open(res["jsonl_path"]) if l.strip()]
new_ids = {r["doc_id"] for r in recs}
errs = []
if len(recs) != 4000: errs.append(f"{len(recs)} records, expected 4000")
if len(new_ids) != 2000: errs.append(f"{len(new_ids)} unique documents, expected 2000")
if new_ids & old_ids: errs.append(f"{len(new_ids & old_ids)} documents overlap the old sample")
if new_ids & bl: errs.append(f"{len(new_ids & bl)} documents overlap the blacklist")
by_split = collections.defaultdict(set)
for r in recs: by_split[r["split"]].add(r["doc_id"])
for x, y in (("fit", "select"), ("fit", "test"), ("select", "test")):
    if by_split[x] & by_split[y]: errs.append(f"documents shared between {x} and {y}")
per = collections.Counter((r["sub_behavior"], r["split"]) for r in recs)
pairs = collections.defaultdict(list)
for r in recs: pairs[r["pair_id"]].append(r)
for pid, ps in pairs.items():
    if len(ps) != 2 or ps[0]["label"] == ps[1]["label"] or ps[0]["target_token_ids"] != ps[1]["target_token_ids"] or ps[0]["t"] != ps[1]["t"]:
        errs.append(f"pair {pid} is not an opposite-label, matched-token, matched-position pair"); break
from sklearn.metrics import roc_auc_score
score = [sum((i + 7) * int(v) for i, v in enumerate(r["target_token_ids"])) % 9973 for r in recs]
auc = roc_auc_score([int(r["label"]) for r in recs], score)
if abs(auc - 0.5) > 1e-12: errs.append(f"four-token-ID scorer AUROC {auc} != 0.5")
summary = {"seed": a.seed, "jsonl_sha256": res["jsonl_sha256"], "records": len(recs), "unique_docs": len(new_ids), "per_sub_split_records": {f"{k[0]}|{k[1]}": v for k, v in sorted(per.items())},
           "scorer_auroc": auc, "old_sha256": a.old_sha256, "errors": errs, "stats": {k: v for k, v in res["stats"].items() if isinstance(v, (int, float, str))}}
(out_dir / "audit.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k != "stats"}, indent=1), flush=True)
if errs: fail("; ".join(errs))
print("[workshop_build] audit passed", flush=True)
