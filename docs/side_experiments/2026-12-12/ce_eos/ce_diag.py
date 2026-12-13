"""The deduped model scores CE 5.9-7.0 on windows 0-3 and about the non-deduped model's CE on windows 4-7.  Why?  Read-only.
Same 8 windows as evaluate.py (stream_windows, seed 999).  Read order, fixed before the run:
(1) gpu_batch8 reproduces 3.594 (nd) and 5.0515 (dd).
(2) Per window, do gpu_one_at_a_time, gpu_reversed_batch, gpu_eager_attention and cpu_batch8 agree with gpu_batch8 to within 0.01?
    A condition that removes the gap means a compute-path fault (and dd activations, so dd FVE, are then suspect too).
    All five agreeing means the model weights really give that loss on this text on this software stack.
(3) Token ids are saved so the same windows can be scored on a second machine."""
import json, socket, sys
import torch
import transformers
from transformers import AutoModelForCausalLM
from stsae.data.windows import stream_windows

names = ("EleutherAI/pythia-160m", "EleutherAI/pythia-160m-deduped")
ids = torch.stack([torch.from_numpy(w).long() for _, w in zip(range(8), stream_windows(names[0], seed=999))])
out = {"token_ids": ids.tolist()}
out["run"] = {"host": socket.gethostname(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "transformers": transformers.__version__}

def nll(lm, x):  # [B, L-1]
    with torch.no_grad():
        lp = lm(x).logits[:, :-1].log_softmax(-1)
    return -lp.gather(2, x[:, 1:, None]).squeeze(-1).cpu()

for m in names:
    r = {}
    for attn in ("default", "eager"):
        kw = {} if attn == "default" else {"attn_implementation": "eager"}
        lm = AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float32, **kw).cuda().eval()
        g = ids.cuda()
        if attn == "default":
            r["attention_used"] = lm.config._attn_implementation
            full = nll(lm, g)
            r["gpu_batch8"] = full
            r["gpu_one_at_a_time"] = torch.cat([nll(lm, g[i:i + 1]) for i in range(8)])
            r["gpu_reversed_batch"] = nll(lm, g.flip(0)).flip(0)
            r["cpu_batch8"] = nll(lm.cpu(), ids)
        else:
            r["gpu_eager_attention"] = nll(lm, g)
        del lm
    short = m.split("/")[1]
    out[short] = {"attention_used": r.pop("attention_used"),
                  "per_window": {k: [round(float(v), 3) for v in t.mean(1)] for k, t in r.items()},
                  "mean": {k: round(float(t.mean()), 4) for k, t in r.items()},
                  "gpu_batch8_by_position[0:16,16:64,64:128,128:255]": [[round(float(t[a:b].mean()), 2) for a, b in ((0, 16), (16, 64), (64, 128), (128, 255))] for t in r["gpu_batch8"]]}
json.dump(out, open(sys.argv[1], "w"))
print(json.dumps({k: v for k, v in out.items() if k != "token_ids"}, indent=1))
