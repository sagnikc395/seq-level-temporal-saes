"""Why does the deduped run report clean CE 5.05 against 3.59?  Read-only.  Rebuild the 8 windows evaluate.py scores, under both model names,
and score BOTH models on BOTH sets (2 x 2), so the text and the weights are separated.

Read order, fixed before the run: (1) the two diagonal cells must reproduce the stored values, model nd on text nd = 3.594 and model dd on text dd = 5.0515;
if they do not, the live stream or the code has changed since and the 2 x 2 does not measure what the evaluation saw.  (2) Only then: identical_token_ids,
and the off-diagonal cells.  (3) Weight hashes against the Hugging Face blob names, on COOK and on the Mac."""
import hashlib, json, os, sys
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from stsae.data.windows import stream_windows

names = ("EleutherAI/pythia-160m", "EleutherAI/pythia-160m-deduped")
W = {n: torch.stack([torch.from_numpy(w).long() for _, w in zip(range(8), stream_windows(n, seed=999))]) for n in names}
out = {"identical_token_ids": bool(torch.equal(W[names[0]], W[names[1]]))}
tok = AutoTokenizer.from_pretrained(names[0])
for n, ids in W.items():
    out[f"window_heads[{n}]"] = [tok.decode(r[:40].tolist()) for r in ids]
for m in names:
    lm = AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float32).cuda().eval()
    for s, ids in W.items():
        with torch.no_grad():
            lp = lm(ids.cuda()).logits[:, :-1].log_softmax(-1)
        ce = -lp.gather(2, ids.cuda()[:, 1:, None]).squeeze(-1)
        out[f"ce model={m.split('/')[1]} text={s.split('/')[1]}"] = {"mean": float(ce.mean()), "per_window": [round(float(v), 3) for v in ce.mean(1)]}
    d = Path(snapshot_download(m, local_files_only=True))
    out[f"weights_sha256_and_blob_name[{m}]"] = {f.name: [hashlib.sha256(f.read_bytes()).hexdigest(), f.resolve().name] for f in sorted(d.iterdir()) if f.suffix in (".safetensors", ".bin")}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if not k.startswith("window_heads")}, indent=1))
