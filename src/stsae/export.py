"""Export a run's decoder kernels for Stage 2 arm 7, in a frozen schema (#33).

    python -m stsae.export --run <run_id> --out results/stage3/kernels/<run_id>/

Reads ``results/<run_id>/{dictionary.safetensors,metrics.json,config.yaml}``;
writes ``kernels.safetensors`` (one tensor, ``kernels``, ``[M, K, d]`` float32)
and ``meta.json``.

The permutation from the source is the identity.  ``train/loop.py:save_dictionary``
already stores ``W_dec`` as ``[M, K, d]``, the ``kernels()`` permutation of the
model's ``[M, d, K]`` parameter, so the exported bytes equal the source tensor.

Which position a kernel tap lands on, and in which space the numbers live, is
what Stage 2 needs to inject correctly.  It is written into ``meta.json``, not
left to a reader of the training code:

* ``tap_lag``: ``kernels[m, tau]`` is written at SAE index ``s + tau - dec_offset``
  when atom ``m`` fires at ``s``.  ``dec_offset`` is 0 for a causal run (tau = 0
  lands on the firing position) and ``(K - 1) // 2`` for a non-causal one.
* ``position``: SAE index ``s`` and original token position ``p`` are related by
  ``p = s + 1`` (#41) because the run dropped the attention sink (``drop_sink``);
  the export raises for a run that did not.  Tap ``tau`` of an atom firing at
  ``s`` therefore lands on original position ``s + 1 + tau - dec_offset``.
  Stage 2 injects at the original position.
* ``hidden_states_index``: which residual-stream depth the kernels were trained on, as an index into the model's ``hidden_states``
  (``hidden_states[i]`` is the output of block ``i - 1``).  Stage 1's "layer 8" is ``hidden_states[9]``, so compare this field, not the word "layer".
  It is the run's configured ``data.layer``; ``hidden_states_index_source`` says
  whether it was also checked against the activation cache's own ``meta.json``.
* ``space``: kernels are in scaled space, ``x = scale_c * h``.  A vector to add to
  the residual stream is ``kernel / scale_c``.

Nothing is guessed: a missing field raises, and a kernel slice whose Frobenius
norm is not 1 within ``NORM_TOL`` is reported by raising, never renormalised.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import load_file, save_file

#: A kernel slice ``[K, d]`` must have Frobenius norm 1 within this.
NORM_TOL = 1e-5

KERNELS_FILE = "kernels.safetensors"
META_FILE = "meta.json"
KERNELS_KEY = "kernels"

#: Every field ``meta.json`` carries.  The export fails if one cannot be filled.
META_FIELDS = (
    "run_id", "arm", "model", "model_revision", "hidden_states_index", "hidden_states_index_source", "depth", "K", "M", "k_bar", "effective_l0",
    "scale_c", "burn_in", "threshold", "causal", "dec_offset", "tap_lag", "position", "space",
    "shape", "dtype", "git_sha", "source_sha256",
)


class ExportError(ValueError):
    """The run cannot be exported without guessing a field or renormalising a kernel."""


def _require(d: dict, key: str, where: str):
    if key not in d or d[key] is None or d[key] == "":
        raise ExportError(f"{where}: missing field {key!r}")
    return d[key]


def dec_offset(causal: bool, kernel_width: int) -> int:
    """The crop offset ``ConvSAE`` applies after ``conv_transpose1d`` (``models/conv_sae.py``)."""
    return 0 if causal else (kernel_width - 1) // 2


def norm_violations(kernels: torch.Tensor, tol: float = NORM_TOL) -> list[tuple[int, float]]:
    """``(atom index, norm)`` for every ``[K, d]`` slice whose Frobenius norm is not 1 within ``tol``."""
    norms = kernels.float().flatten(1).norm(dim=1)
    bad = (norms - 1.0).abs() > tol
    return [(int(i), float(norms[i])) for i in torch.nonzero(bad).flatten()]


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_meta(run_dir: Path, kernels: torch.Tensor, threshold: torch.Tensor, header: dict) -> dict:
    """Fill every ``META_FIELDS`` entry from the run's own files, or raise naming the one that is missing."""
    rid = run_dir.name
    metrics_path, config_path = run_dir / "metrics.json", run_dir / "config.yaml"
    for p in (metrics_path, config_path):
        if not p.exists():
            raise ExportError(f"{rid}: no {p.name}; cannot fill meta.json")
    metrics = json.loads(metrics_path.read_text())
    config = yaml.safe_load(config_path.read_text()) or {}
    mcfg = config.get("model") or {}

    m, k, d = kernels.shape
    if "kernel_width" in metrics and int(metrics["kernel_width"]) != k:
        raise ExportError(f"{rid}: metrics.json says K={metrics['kernel_width']} but the kernels have K={k}")
    if "n_atoms" in metrics and int(metrics["n_atoms"]) != m:
        raise ExportError(f"{rid}: metrics.json says M={metrics['n_atoms']} but the kernels have M={m}")
    causal = bool(_require(mcfg, "causal", f"{rid}/config.yaml model"))
    if _require(metrics, "drop_sink", f"{rid}/metrics.json") is not True:
        raise ExportError(f"{rid}: drop_sink is not true, so p = s + 1 does not hold and the position rule would be wrong")
    git_sha = _require(metrics, "git_sha", f"{rid}/metrics.json")
    if git_sha == "unknown":
        raise ExportError(f"{rid}: git_sha is 'unknown' (train/loop.py:git_sha failed); the export would not be traceable")

    layer = header.get("layer")
    if layer in (None, ""):
        layer = (config.get("data") or {}).get("layer")
    if layer in (None, ""):
        raise ExportError(f"{rid}: no layer in the safetensors metadata or config data.layer")
    layer, source = int(layer), "config data.layer; the activation cache's meta.json was not reachable (or data.root is relative), so not checked"
    root = (config.get("data") or {}).get("root")
    if root and Path(root).is_absolute() and (Path(root) / "meta.json").exists():     # a relative root would resolve against wherever the export runs
        cache_layer = int(json.loads((Path(root) / "meta.json").read_text())["layer"])
        if cache_layer != layer:
            raise ExportError(f"{rid}: config data.layer={layer} but the activation cache at {root} was built at layer {cache_layer}")
        source = "config data.layer, equal to the activation cache's meta.json layer"

    off = dec_offset(causal, k)
    meta = {
        "run_id": _require(metrics, "run_id", f"{rid}/metrics.json"),
        "arm": _require(metrics, "arm", f"{rid}/metrics.json"),
        "model": _require(metrics, "model_name", f"{rid}/metrics.json"),
        "model_revision": _require(metrics, "model_revision", f"{rid}/metrics.json"),
        # The cache and the loader take ``hidden_states[layer]`` (data/activations.py), so ``layer`` is that index, not a block number:
        # hidden_states[i] is the output of block i - 1 and hidden_states[0] is the embedding.  Stage 1 calls hidden_states[9] "layer 8".
        "hidden_states_index": layer,
        "hidden_states_index_source": source,
        "depth": f"hidden_states[{layer}] = " + (f"output of transformer block {layer - 1}" if layer else "the embedding"),
        "K": k,
        "M": m,
        "k_bar": float(_require(metrics, "k", f"{rid}/metrics.json")),
        "effective_l0": float(_require(metrics, "effective_l0", f"{rid}/metrics.json")),
        "scale_c": float(_require(metrics, "scale_c", f"{rid}/metrics.json")),
        "burn_in": int(_require(metrics, "burn_in", f"{rid}/metrics.json")),
        "threshold": float(threshold),
        "causal": causal,
        "dec_offset": off,
        "tap_lag": f"kernels[m, tau] is written at SAE index s + tau - {off} when atom m fires at s"
                   + (" (tau = 0 lands on the firing position)" if off == 0 else ""),
        "position": "the attention sink was dropped, so SAE index s is original position p = s + 1 (#41); tap tau lands on original position s + 1 + tau - dec_offset",
        "space": "scaled: x = scale_c * h; the vector to add to the residual stream is kernel / scale_c",
        "shape": [m, k, d],
        "dtype": "float32",
        "git_sha": git_sha,
        "source_sha256": None,
    }
    return meta


def export_run(run_dir: str | Path, out_dir: str | Path) -> Path:
    """Write ``kernels.safetensors`` and ``meta.json`` under ``out_dir``; return ``out_dir``."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    src = run_dir / "dictionary.safetensors"
    if not src.exists():
        raise ExportError(f"{run_dir.name}: no dictionary.safetensors")
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists() and json.loads(metrics_path.read_text()).get("DUMMY"):
        raise ExportError(f"{run_dir.name}: a dummy run (no real scale, model or layer); nothing to export")
    tensors = load_file(str(src))
    if "W_dec" not in tensors or tensors["W_dec"].ndim != 3:
        raise ExportError(f"{run_dir.name}: W_dec must be [M, K, d], got "
                          f"{tuple(tensors['W_dec'].shape) if 'W_dec' in tensors else 'missing'}")
    if "threshold" not in tensors:
        raise ExportError(f"{run_dir.name}: no threshold tensor in the dictionary")
    with safe_open(str(src), "pt") as f:
        header = dict(f.metadata() or {})

    kernels = tensors["W_dec"].float().contiguous()
    bad = norm_violations(kernels)
    if bad:
        worst = max(bad, key=lambda t: abs(t[1] - 1.0))
        raise ExportError(f"{run_dir.name}: {len(bad)} of {kernels.shape[0]} kernels have Frobenius norm outside "
                          f"1 +/- {NORM_TOL:g} (first: atom {bad[0][0]} norm {bad[0][1]:.7f}; worst: atom {worst[0]} "
                          f"norm {worst[1]:.7f}); not renormalised")

    meta = build_meta(run_dir, kernels, tensors["threshold"], header)
    meta["source_sha256"] = _sha256(src)
    missing = [f for f in META_FIELDS if meta.get(f) is None]
    if missing:                                    # cannot happen unless META_FIELDS and build_meta drift apart
        raise ExportError(f"{run_dir.name}: meta.json fields unfilled: {missing}")

    if (out_dir / KERNELS_FILE).exists() or (out_dir / META_FILE).exists():
        raise ExportError(f"{out_dir} already holds an export; results are never overwritten (use a new directory)")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({KERNELS_KEY: kernels}, str(out_dir / KERNELS_FILE))
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2) + "\n")
    return out_dir


def load_kernels(export_dir: str | Path) -> tuple[torch.Tensor, dict]:
    """Read an export back: ``(kernels [M, K, d], meta)``.  Raises if the two disagree on shape or any field is absent."""
    export_dir = Path(export_dir)
    meta = json.loads((export_dir / META_FILE).read_text())
    absent = [f for f in META_FIELDS if f not in meta]
    if absent:
        raise ExportError(f"{export_dir}: meta.json lacks {absent}")
    kernels = load_file(str(export_dir / KERNELS_FILE))[KERNELS_KEY]
    if list(kernels.shape) != list(meta["shape"]) or (meta["K"], meta["M"]) != (kernels.shape[1], kernels.shape[0]):
        raise ExportError(f"{export_dir}: kernels shape {tuple(kernels.shape)} disagrees with meta.json {meta['shape']}")
    return kernels, meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="run id under --results")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", help="default: <results>/stage3/kernels/<run_id>")
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else Path(args.results) / "stage3" / "kernels" / args.run
    print(f"exported -> {export_run(Path(args.results) / args.run, out)}")


if __name__ == "__main__":
    main()
