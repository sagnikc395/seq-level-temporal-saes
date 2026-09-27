"""Build ``tests/fixtures/tiny_acts.npz`` -- the Day-1 interface (PLAN.md 6.1).

64 windows x 256 tokens x 768 dims of real Pythia-160m layer-8 activations,
fp16, ~25 MB, committed to git.  B and C develop and unit-test everything
against this on a laptop, with no GPU and no Unity account.

    python scripts/make_fixture.py                 # real activations (needs net+torch+transformers)
    python scripts/make_fixture.py --synthetic     # placeholder with temporal structure, no deps
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "tiny_acts.npz"


def synthetic(n_windows: int, window_len: int, d_model: int, seed: int) -> np.ndarray:
    """Activations with planted temporal motifs, so a Conv-SAE has something to
    find and the eval code has a signal to be non-degenerate on."""
    rng = np.random.default_rng(seed)
    n_motifs, kw = 32, 4
    motifs = rng.standard_normal((n_motifs, kw, d_model)).astype(np.float32)
    motifs /= np.linalg.norm(motifs.reshape(n_motifs, -1), axis=1)[:, None, None]

    x = 0.1 * rng.standard_normal((n_windows, window_len, d_model)).astype(np.float32)
    for w in range(n_windows):
        for _ in range(window_len // 8):
            m = rng.integers(n_motifs)
            t = rng.integers(0, window_len - kw)
            amp = float(abs(rng.normal(3.0, 1.0)))
            x[w, t : t + kw] += amp * motifs[m]
    return x


def real(model_name: str, layer: int, n_windows: int, window_len: int, seed: int) -> np.ndarray:
    import torch

    from stsae.data.windows import stream_windows
    from transformers import AutoModelForCausalLM

    lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).eval()
    ids = [torch.from_numpy(w).long() for _, w in zip(range(n_windows), stream_windows(model_name, window_len, seed=seed))]
    with torch.no_grad():
        hs = lm(torch.stack(ids), output_hidden_states=True).hidden_states[layer]
    return hs.numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--n-windows", type=int, default=64)
    ap.add_argument("--window-len", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=768, help="synthetic only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    if args.synthetic:
        acts = synthetic(args.n_windows, args.window_len, args.d_model, args.seed)
        source = "synthetic"
    else:
        acts = real(args.model, args.layer, args.n_windows, args.window_len, args.seed)
        source = f"{args.model}@layer{args.layer}"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, acts=acts.astype(np.float16), source=np.array(source))
    print(f"wrote {out} shape={acts.shape} source={source} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
