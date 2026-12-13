# What is on COOK, and how to use or rebuild it

Everything below was built by the baseline and Conv-SAE runs described in [README.md](README.md). Root on COOK:
`/nfs/cook-home/dparpani/stsae_base` (written `$B` below).

## Who can read it today
**Only its owner.** The folders under `$B` are world-readable, but the home directory above them is private (`drwx------`), so
another account cannot reach them. Until access is arranged, use the rebuild steps below, or ask Deepesh for the files you need.

## What is there
| path | size | contents |
|---|---|---|
| `$B/acts525M` | 752 GB | hook 9 activations, `EleutherAI/pythia-160m` (revision `50f5173d`), 525M tokens, scale c = 1.11725 |
| `$B/acts525M_dd` | 752 GB | the same for `EleutherAI/pythia-160m-deduped` (revision `582159a2`), scale c = 1.10101 |
| `$B/results/<run_id>/` | 94 GB in all | one folder per trained SAE: `config.yaml`, `metrics.json`, `dictionary.safetensors`, `ckpt/`, `ckpt_keep/` |

Both caches use `monology/pile-uncopyrighted` revision `3be90335`, the same seed and the same layout: 501 files
`shard_NNNNN.safetensors`, key `acts`, shape `[4096 windows, 256 tokens, 768]`, bfloat16 (the last shard is partial), plus
`meta.json` and `manifest.json`. No token ids are stored. The values are raw `hidden_states[9]`, position 0 included. An SAE
reads `x_s = c * h_{s+1}`, with position 0 dropped (`stsae.data.activations.XConvention`).

`dictionary.safetensors` holds `W_enc [M, d, K]`, `W_dec [M, K, d]`, `b_enc`, `b_dec` and `threshold` (K = 1 for the token-level
arms). The 57 dictionaries together are 5.7 GB; almost all of the rest of `results/` is checkpoints.

Run ids: `bt16k-<arm>-s<seed>-b<tokens>`, arm `batchtopk`, `tsae` or `conv4`. A `-dd` suffix is the deduped model; the Conv
runs on the other model end in `-nd`. `bt16k-diag-*` are one-seed diagnostics at 50M, most of them off the 20-write budget.

## Reading a dictionary and a shard
Run this with `cook_baseline.patch` applied (step 1 below). Without it, `XConvention` rejects about one random 16-window
batch in five because its norm tolerance is too tight; the scale itself is right.

```python
from safetensors.torch import load_file
from stsae.data.activations import CacheMeta, XConvention
from stsae.eval.core import load_run

acts = "/nfs/cook-home/dparpani/stsae_base/acts525M"
model, cfg = load_run("/nfs/cook-home/dparpani/stsae_base/results/bt16k-conv4-s0-b500M-nd", device="cuda")
meta = CacheMeta.load(acts)
x = XConvention(meta.scale, True, meta.d_model, context=acts)(load_file(f"{acts}/shard_00000.safetensors")["acts"][:16].cuda().float())
z = model.encode(x, use_threshold=True)   # [B, M, L]
x_hat = model.decode(z)                   # [B, L, d]
```

## Rebuilding
The launchers in `scripts/baselines_cook/` use `B=$HOME/stsae_base`, so each person builds in their own home.

1. Put a copy of the repo at `$HOME/stsae_base/repo`, and apply `docs/baselines/cook_baseline.patch` to its `src/` with
   `git apply -p1` (it still applies to `main` at b9d67c5; see "Reproducing" in [README.md](README.md)). Put the launchers at `$HOME/stsae_base/scripts`.
2. Make a venv at `$HOME/venvs/cs684` on the module `llm-r580/2026.09`. The versions used: torch 2.13.0 (from the module),
   transformers 4.57.6, datasets 4.0.0, safetensors 0.6.2, numpy 2.3.3, PyYAML 6.0.3, zstandard 0.26.0. Make `$HOME/stsae_base/logs`.
3. Cache, then check it: `sbatch --array=0-15 cache.sbatch`, then `cache_finish.sbatch`. For the deduped model:
   `sbatch --array=0-23 cache_dd.sbatch`, then `cache_dd_finish.sbatch`. Each cache is 752 GB, so check free space first.
4. Train: `train_run.sbatch` and `train_link.sbatch`, as listed under "Reproducing" in [README.md](README.md).

The `#SBATCH --output` lines in these scripts contain the author's home path; change them to your own before submitting.
