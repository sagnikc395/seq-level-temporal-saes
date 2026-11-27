"""Build ``tests/fixtures/tiny_acts.npz`` -- the Day-1 interface (PLAN.md 6.1).

64 windows x 256 tokens of real Pythia-160m layer-8 activations, fp16,
~25 MB at d=768, committed to git.  B and C develop and unit-test everything
against this on a laptop, with no GPU and no Unity account.

Also writes the ``token_ids`` that produced those activations and a per-token
``doc_id``: a Stage 1 probe target is a token-level label and a Stage 2 arm
injects at a token position, and Stage 1 splits probes by document (#1).

    python scripts/make_fixture.py                 # real activations (needs net+torch+transformers)
    python scripts/make_fixture.py --synthetic     # placeholder with temporal structure, no deps
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from stsae.data.windows import doc_ids, pack_windows

FIXTURE_VERSION = 3  # 3: position 0 carries the attention sink (#25)
SYNTH_VOCAB, SYNTH_EOS = 50_304, 0  # pythia-160m tokenizer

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

    # Position 0 is the attention sink: in a real residual stream its norm is
    # ~10x every other position.  The fixture has to carry that, or dropping it
    # (#25) is untested and the fixed scale c cannot be checked against
    # sqrt(d) -- the sink alone moves E||x|| by ~3.5%.
    sink = rng.standard_normal((n_windows, d_model)).astype(np.float32)
    sink /= np.linalg.norm(sink, axis=1, keepdims=True)
    x[:, 0] = 10.0 * float(np.median(np.linalg.norm(x[:, 1:], axis=-1))) * sink
    return x


def synthetic_token_ids(n_windows: int, window_len: int, seed: int) -> np.ndarray:
    """Random ids packed into EOS-separated "documents", so the synthetic fixture
    has document boundaries in exactly the layout the real one does."""
    # separate rng stream from synthetic(): keeps `acts` byte-identical
    rng = np.random.default_rng(seed + 1)

    def docs():
        while True:
            yield rng.integers(1, SYNTH_VOCAB, size=int(rng.integers(40, 200))).tolist()

    windows = pack_windows(docs(), window_len, SYNTH_EOS)
    return np.stack([w for _, w in zip(range(n_windows), windows)])


def real(model_name: str, layer: int, n_windows: int, window_len: int, seed: int):
    """``(acts, token_ids, eos_id)`` from real activations."""
    import torch

    from stsae.data.windows import stream_windows
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).eval()
    ids = [torch.from_numpy(w).long() for _, w in zip(range(n_windows), stream_windows(model_name, window_len, seed=seed))]
    ids = torch.stack(ids)
    with torch.no_grad():
        hs = lm(ids, output_hidden_states=True).hidden_states[layer]
    return hs.numpy(), ids.numpy().astype(np.int32), eos_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--n-windows", type=int, default=64)
    ap.add_argument("--window-len", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=128, help="synthetic only; 128 is the committed fixture")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    if args.synthetic:
        acts = synthetic(args.n_windows, args.window_len, args.d_model, args.seed)
        token_ids = synthetic_token_ids(args.n_windows, args.window_len, args.seed)
        eos_id, model, layer = SYNTH_EOS, "synthetic", -1
    else:
        acts, token_ids, eos_id = real(args.model, args.layer, args.n_windows, args.window_len, args.seed)
        model, layer = args.model, args.layer

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        acts=acts.astype(np.float16),
        token_ids=token_ids,
        doc_id=doc_ids(token_ids, eos_id),
        version=np.array(FIXTURE_VERSION),
        model=np.array(model),
        layer=np.array(layer),
        eos_id=np.array(eos_id),
        seed=np.array(args.seed),
    )
    print(f"wrote {out} shape={acts.shape} model={model} layer={layer} "
          f"docs={int(doc_ids(token_ids, eos_id).max()) + 1} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
