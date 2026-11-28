"""Cache layer-L residual activations from a LOCAL jsonl text file, in the shard format `CachedShardLoader` reads.

`stsae.data.activations.cache_activations` streams the Pile from Hugging Face and resolves revisions over the network, so it
cannot run on COOK compute nodes (no outbound internet). This is the same output -- `shard_XXXXX.safetensors` holding
`acts [n, window_len, d]` in bfloat16, `meta.json`, `manifest.json` -- built from a text file prefetched on the login node.

Pythia-160M's layer-L residual is `hidden_states[L]`; the model is truncated to its first L layers with the final layer norm
replaced by Identity, so `hidden_states[-1]` equals the full model's `hidden_states[L]` (checked in `--check-trunc`).
Windows are packed end-to-end with an EOS separator (`windows.pack_windows`), exactly as the repo does.
Resumable: a finished shard is never recomputed (tokenisation is deterministic, so window alignment is preserved).

shortcut: one process, one GPU, sequential shards, upgrade to a SLURM array if the 50M-token cache ever needs to be built faster.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.environ.get("STSAE_SRC", str(Path(__file__).resolve().parents[2] / "src")))
from stsae.data.activations import CacheMeta, build_manifest, shard_path  # noqa: E402
from stsae.data.windows import pack_windows  # noqa: E402


def docs(path: str, tok):
    with open(path) as f:
        for line in f:
            text = json.loads(line).get("text")
            if text:
                yield tok(text, add_special_tokens=False)["input_ids"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=50_000_000)
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--window-len", type=int, default=256)
    ap.add_argument("--windows-per-shard", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--revision", default="50f5173d932e8e61f858120bcb800b97af589f46")
    ap.add_argument("--check-trunc", action="store_true")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    full = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=torch.float32).to(dev).eval()
    lm = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=torch.float32).to(dev).eval()
    lm.gpt_neox.layers = lm.gpt_neox.layers[:a.layer]
    lm.gpt_neox.final_layer_norm = torch.nn.Identity()
    d = lm.config.hidden_size

    @torch.no_grad()
    def acts_of(ids):                                   # ids [B, L] long -> [B, L, d] float32, layer-L residual
        return lm.gpt_neox(ids.to(dev), output_hidden_states=True).hidden_states[-1]

    n_windows = a.tokens // a.window_len
    n_shards = math.ceil(n_windows / a.windows_per_shard)
    stats_path = out / "norm_stats.json"            # cumulative at shard boundaries, so a resumed cache gets the same scale c
    cum = json.loads(stats_path.read_text()) if stats_path.exists() else {"sq_all": 0.0, "n_all": 0, "sq_nosink": 0.0, "n_nosink": 0}
    sq_all = sq_nosink = 0.0; n_all = n_nosink = 0  # the shard being built
    buf: list[torch.Tensor] = []; batch: list[torch.Tensor] = []
    shard_i = made = 0; t0 = time.time(); checked: list[int] = []

    def flush() -> None:
        nonlocal sq_all, sq_nosink, n_all, n_nosink
        if not batch:
            return
        ids = torch.stack(batch); batch.clear()
        if shard_i >= resume_from:                      # skip the forward pass for finished shards
            h = acts_of(ids)
            if a.check_trunc and not checked:
                with torch.no_grad():
                    ref = full(ids.to(dev), output_hidden_states=True).hidden_states[a.layer]
                print(f"[check-trunc] max|trunc - full[{a.layer}]| = {float((h - ref).abs().max()):.2e}", flush=True)
                checked.append(1)
            nrm = h.norm(dim=-1)
            sq_all += float(nrm.sum()); n_all += nrm.numel()
            sq_nosink += float(nrm[:, 1:].sum()); n_nosink += nrm[:, 1:].numel()
            buf.extend(h.to(torch.bfloat16).cpu().unbind(0))
        else:
            buf.extend([None] * ids.shape[0])           # placeholder keeps window counting aligned

    def commit_stats() -> None:
        nonlocal sq_all, sq_nosink, n_all, n_nosink
        for k, v in (("sq_all", sq_all), ("n_all", n_all), ("sq_nosink", sq_nosink), ("n_nosink", n_nosink)):
            cum[k] += v
        sq_all = sq_nosink = 0.0; n_all = n_nosink = 0
        stats_path.write_text(json.dumps(cum))

    resume_from = 0
    while shard_path(out, resume_from).exists() and resume_from < n_shards:
        resume_from += 1
    print(f"[cache] {n_windows} windows, {n_shards} shards; resuming at shard {resume_from}", flush=True)

    for w, window in enumerate(pack_windows(docs(a.text, tok), a.window_len, eos)):
        if w >= n_windows:
            break
        batch.append(torch.from_numpy(window).long())
        if len(batch) == a.batch:
            flush()
        while len(buf) >= a.windows_per_shard:
            if shard_i >= resume_from:
                tmp = out / f"shard_{shard_i:05d}.safetensors.tmp"
                save_file({"acts": torch.stack(buf[:a.windows_per_shard])}, str(tmp)); tmp.rename(shard_path(out, shard_i)); made += 1
                commit_stats()
                print(f"[cache] shard {shard_i}/{n_shards} ({(w + 1) * a.window_len / (time.time() - t0):,.0f} tok/s incl. skipped)", flush=True)
            buf = buf[a.windows_per_shard:]; shard_i += 1
    flush()
    if buf and shard_i >= resume_from:
        save_file({"acts": torch.stack(buf)}, str(shard_path(out, shard_i))); made += 1; shard_i += 1; commit_stats()
    if made == 0 and resume_from >= n_shards:
        print("[cache] nothing to do", flush=True)

    side = json.loads(Path(a.text + ".meta.json").read_text()) if Path(a.text + ".meta.json").exists() else {}
    n_a, n_n = cum["n_all"], cum["n_nosink"]
    scale_all = math.sqrt(d) / (cum["sq_all"] / n_a) if n_a else 1.0
    if n_a:
        print(f"[scale] repo formula (all positions, sink included): c={scale_all:.4f} (mean norm {cum['sq_all'] / n_a:.3f}); "
              f"excluding the sink: c={math.sqrt(d) / (cum['sq_nosink'] / n_n):.4f} (mean norm {cum['sq_nosink'] / n_n:.3f})", flush=True)
        CacheMeta(model_name=a.model, layer=a.layer, window_len=a.window_len, d_model=d, n_windows=n_windows, n_shards=n_shards,
                  scale=scale_all, n_tokens=n_windows * a.window_len, model_revision=a.revision,
                  dataset="monology/pile-uncopyrighted (local jsonl sample)", dataset_revision=json.dumps(side) or str(a.text),
                  split="train", command=list(sys.argv)).save(out)
    build_manifest(out)


if __name__ == "__main__":
    main()
