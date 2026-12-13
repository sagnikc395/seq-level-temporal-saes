"""#15 input: raw hidden_states[9] for the first 300 pile-10k documents with >= 256 tokens, ONE document per row (no packing, no special tokens).
python extract_pile10k.py MODEL MODEL_REV DATASET_REV OUT.pt   -> OUT.pt [300, 256, 768] float32, OUT.json provenance"""
import hashlib, json, sys
from pathlib import Path
import torch
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name, rev, ds_rev, out = sys.argv[1:5]
N, L, HS = 300, 256, 9
tok = AutoTokenizer.from_pretrained(model_name, revision=rev)
rows, used = [], []
# The hub snapshot at the pinned revision, read directly: datasets 4.0 cannot load it offline. One parquet file, rows in dataset order.
snap = snapshot_download("NeelNanda/pile-10k", repo_type="dataset", revision=ds_rev, local_files_only=True)
[parquet] = sorted(Path(snap, "data").glob("train-*.parquet"))
texts = pq.read_table(parquet, columns=["text"]).column("text").to_pylist()
assert len(texts) == 10000, len(texts)
for i, text in enumerate(texts):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) >= L:
        rows.append(ids[:L]); used.append(i)
    if len(rows) == N:
        break
assert len(rows) == N, f"only {len(rows)} documents with >= {L} tokens"
x = torch.tensor(rows)
lm = AutoModelForCausalLM.from_pretrained(model_name, revision=rev, torch_dtype=torch.float32).to("cuda").eval()
with torch.no_grad():
    h = torch.cat([lm(x[i:i + 16].cuda(), output_hidden_states=True).hidden_states[HS].cpu() for i in range(0, N, 16)])
assert h.shape[:2] == (N, L) and bool(torch.isfinite(h).all())
torch.save(h, out)
json.dump({"model": model_name, "model_revision": rev, "dataset": "NeelNanda/pile-10k", "dataset_revision": ds_rev, "hs_index": HS,
           "doc_indices": used, "parquet_sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(), "token_ids_sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest()}, open(out + ".json", "w"))
print(f"wrote {out} {tuple(h.shape)}; dataset docs {used[0]}..{used[-1]}")
