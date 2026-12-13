"""The #33 gate: kernels exported for Stage 2 arm 7 are the trained ones, in a frozen schema.

Known answer: the exported tensor is byte-equal to the source ``W_dec`` (the
documented permutation is the identity, ``kernels()`` having been applied when
the run was saved); every kernel has unit Frobenius norm; and the lag the
``meta.json`` states is the lag the model's own ``decode`` applies, checked by
decoding a one-hot code through the real ``ConvSAE``.

Must-fail: a run whose ``meta.json`` cannot be filled raises naming the field;
a kernel whose norm is not 1 within 1e-5 raises and is not renormalised.
"""

from __future__ import annotations

import json

import pytest
from conftest import FIXTURE_RESULTS
import torch
import yaml
from safetensors.torch import load_file, save_file

from stsae.export import KERNELS_KEY, META_FIELDS, ExportError, dec_offset, export_run, load_kernels, norm_violations
from stsae.models.conv_sae import ConvSAE, ConvSAEConfig
from stsae.train.loop import save_dictionary

D, M, K = 12, 6, 4


def _model(causal: bool = True, k: int = K) -> ConvSAE:
    torch.manual_seed(0)
    model = ConvSAE(ConvSAEConfig(d_model=D, n_atoms=M, kernel_width=k, k=5, causal=causal))
    model.normalize_decoder_()
    return model


def _run(tmp_path, model: ConvSAE, *, causal: bool = True, drop: str | None = None, **metric_overrides):
    """A results/<run_id>/ dir shaped like a real run's (metrics fields as ``train/loop.py`` writes them)."""
    run = tmp_path / "results" / "run-x"
    run.mkdir(parents=True)
    save_dictionary(model, run, {"seed": 0, "arm": "conv", "data": {"layer": 8}})
    metrics = {"run_id": "run-x", "arm": "conv", "kernel_width": model.cfg.kernel_width, "n_atoms": M, "k": 5, "effective_l0": 20.0,
               "scale_c": 7.58, "burn_in": 14, "model_name": "EleutherAI/pythia-160m", "model_revision": "a" * 40, "git_sha": "abc123",
               "drop_sink": True, **metric_overrides}
    if drop:
        metrics.pop(drop)
    (run / "metrics.json").write_text(json.dumps(metrics))
    (run / "config.yaml").write_text(yaml.safe_dump({"arm": "conv", "model": {"causal": causal}}))
    return run


# --- known answer -----------------------------------------------------------

def test_exported_kernels_are_byte_equal_to_the_source_and_unit_norm(tmp_path):
    model = _model()
    run = _run(tmp_path, model)
    out = export_run(run, tmp_path / "out")
    exported, meta = load_kernels(out)
    source = load_file(str(run / "dictionary.safetensors"))["W_dec"]
    assert exported.shape == (M, K, D)
    assert exported.numpy().tobytes() == source.numpy().tobytes()
    assert torch.equal(exported, model.kernels())                      # kernels() is the one permutation
    assert norm_violations(exported) == []
    assert set(META_FIELDS) <= set(meta)
    assert (meta["K"], meta["M"], meta["hidden_states_index"], meta["scale_c"], meta["burn_in"]) == (K, M, 8, 7.58, 14)
    assert "layer" not in meta                                          # one depth field, so two meanings cannot sit side by side
    assert "output of transformer block 7" in meta["depth"] and "not checked" in meta["hidden_states_index_source"]
    assert "s + 1 + tau" in meta["position"]


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("k", [4, 3])
def test_stated_lag_is_the_lag_the_model_decodes(tmp_path, causal, k):
    """A one-hot code at s through the real decode: tap tau lands at s + tau - dec_offset."""
    model = _model(causal, k)
    meta = load_kernels(export_run(_run(tmp_path, model, causal=causal), tmp_path / "out"))
    kernels, meta = meta
    s, atom, length = 7, 2, 16
    acts = torch.zeros(1, M, length)
    acts[0, atom, s] = 1.0
    out = model.decode_nobias(acts)[0].T                                # [L, d]
    off = meta["dec_offset"]
    assert off == dec_offset(causal, k)
    for tau in range(k):
        assert torch.allclose(out[s + tau - off], kernels[atom, tau], atol=1e-6)


def test_load_kernels_rejects_a_shape_that_disagrees_with_meta(tmp_path):
    out = export_run(_run(tmp_path, _model()), tmp_path / "out")
    save_file({KERNELS_KEY: torch.ones(M + 1, K, D)}, str(out / "kernels.safetensors"))
    with pytest.raises(ExportError, match="disagrees"):
        load_kernels(out)


# --- must fail --------------------------------------------------------------

@pytest.mark.parametrize("field", ["scale_c", "model_name", "git_sha", "burn_in", "k", "drop_sink"])
def test_a_run_whose_meta_cannot_be_filled_raises_naming_the_field(tmp_path, field):
    run = _run(tmp_path, _model(), drop=field)
    with pytest.raises(ExportError, match=rf"missing field '{field}'"):
        export_run(run, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_run_with_no_layer_raises(tmp_path):
    run = _run(tmp_path, _model())
    tensors = load_file(str(run / "dictionary.safetensors"))
    save_file(tensors, str(run / "dictionary.safetensors"), metadata={"seed": "0"})
    with pytest.raises(ExportError, match="layer"):
        export_run(run, tmp_path / "out")


def test_a_kernel_off_unit_norm_is_reported_not_renormalised(tmp_path):
    run = _run(tmp_path, _model())
    tensors = load_file(str(run / "dictionary.safetensors"))
    tensors["W_dec"][3] *= 1.001                                        # atom 3 is 1e-3 off, 100x the tolerance
    save_file(tensors, str(run / "dictionary.safetensors"), metadata={"layer": "8"})
    with pytest.raises(ExportError, match=r"atom 3 norm 1\.00"):
        export_run(run, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_committed_dummy_run_is_refused():
    from pathlib import Path

    dummy = FIXTURE_RESULTS / "dummy-conv-K4-M128-k5-s0"
    with pytest.raises(ExportError, match="dummy run"):
        export_run(dummy, Path("/nonexistent-should-not-be-written"))
    assert not Path("/nonexistent-should-not-be-written").exists()


def test_a_run_that_kept_the_sink_is_refused_because_p_is_not_s_plus_one(tmp_path):
    run = _run(tmp_path, _model(), drop_sink=False)
    with pytest.raises(ExportError, match="p = s \\+ 1 does not hold"):
        export_run(run, tmp_path / "out")


def test_an_unknown_git_sha_is_refused(tmp_path):
    run = _run(tmp_path, _model(), git_sha="unknown")
    with pytest.raises(ExportError, match="not be traceable"):
        export_run(run, tmp_path / "out")


def test_an_existing_export_is_never_overwritten(tmp_path):
    run = _run(tmp_path, _model())
    out = export_run(run, tmp_path / "out")
    before = (out / "kernels.safetensors").read_bytes()
    with pytest.raises(ExportError, match="already holds an export"):
        export_run(run, out)
    assert (out / "kernels.safetensors").read_bytes() == before


def _with_cache(run, tmp_path, cache_layer):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "meta.json").write_text(json.dumps({"layer": cache_layer}))
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    cfg["data"] = {"root": str(cache)}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))


def test_a_layer_label_that_disagrees_with_the_activation_cache_is_refused(tmp_path):
    run = _run(tmp_path, _model())
    _with_cache(run, tmp_path, cache_layer=9)
    with pytest.raises(ExportError, match="built at layer 9"):
        export_run(run, tmp_path / "out")


def test_a_layer_label_equal_to_the_cache_is_recorded_as_checked(tmp_path):
    run = _run(tmp_path, _model())
    _with_cache(run, tmp_path, cache_layer=8)
    _, meta = load_kernels(export_run(run, tmp_path / "out"))
    assert "equal to the activation cache" in meta["hidden_states_index_source"]


def test_a_relative_data_root_is_not_checked_against_whatever_sits_at_that_path(tmp_path, monkeypatch):
    run = _run(tmp_path, _model())
    _with_cache(run, tmp_path, cache_layer=9)                             # would raise if it were read
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    cfg["data"] = {"root": "cache"}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    _, meta = load_kernels(export_run(run, tmp_path / "out"))
    assert "not checked" in meta["hidden_states_index_source"]


def test_schema_md_names_exactly_the_meta_fields():
    """The backticked list in results/SCHEMA.md and META_FIELDS cannot drift apart."""
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "results" / "SCHEMA.md").read_text()
    block = text.split("- `meta.json`:")[1].split("Every field is filled")[0]
    assert tuple(re.findall(r"`([a-z_A-Z0-9]+)`", block)) == tuple(f for f in META_FIELDS) + ()  # same order as the code
