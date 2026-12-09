"""Unit and gate tests for activation extraction (E1).

Tests extractor on tiny random GPTNeoX in float32 without downloading weights.
Tests shape, dtype, record order, hs[0] embedding lookup identity, atomic writes,
manifest hashes, and all must-fail regression cases.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM

from stsae.measure.extract import (
    ALLOWED_BEHAVIORS,
    FROZEN_DATASET_SHA256,
    ModelWrapper,
    compute_file_sha256,
    extract_activations,
    get_git_info,
    main,
    parse_hooks_argument,
)


@pytest.fixture(scope="module")
def tiny_gptneox_model() -> torch.nn.Module:
    """Build a tiny randomly-initialized GPTNeoX model in float32."""
    config = GPTNeoXConfig(
        vocab_size=500,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=512,
        use_cache=False,
        torch_dtype="float32",
    )
    model = GPTNeoXForCausalLM(config).to(torch.float32).eval()
    return model


def make_synthetic_behavior_jsonl(
    path: Path,
    n_records: int = 6,
    behavior: str = "structural",
    seq_len: int = 256,
    vocab_size: int = 500,
    seed: int = 42,
) -> str:
    """Write synthetic behavior records with exact token count to jsonl and return its sha256."""
    rng = np.random.RandomState(seed)
    records = []
    splits = ["fit", "select", "test"]

    for i in range(n_records):
        tokens = rng.randint(10, vocab_size, size=seq_len).tolist()
        rec = {
            "text": f"synthetic text {i}",
            "token_ids": tokens,
            "label": bool(i % 2),
            "split": splits[i % 3],
            "doc_id": f"doc_{i // 2}",
            "pair_id": i // 2 + 1,
            "t": 100,
            "behavior": behavior,
            "o": 50,
            "c": 80,
            "quad_id": i // 4 + 1,
            "switch_index": 100,
            "source_article_id": f"art_{i // 2}",
            "prefix_article_id": f"pref_{i // 2}",
            "suffix_article_id": f"suff_{i // 2}",
            "cell": "en_fr" if (i % 2) else "en_en",
        }
        records.append(rec)

    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    return compute_file_sha256(path)


# ============================================================================
# E1: Success paths
# ============================================================================


def test_e1_extractor_shape_dtype_and_manifest(tiny_gptneox_model: torch.nn.Module, tmp_path: Path):
    """E1 success test:

    - shape [N, 256, d]
    - dtype float32
    - record order preserved
    - manifest hashes match array hashes
    """
    jsonl_path = tmp_path / "data.jsonl"
    sha = make_synthetic_behavior_jsonl(jsonl_path, n_records=6, behavior="structural")
    out_dir = tmp_path / "runs" / "acts"

    manifest = extract_activations(
        behavior="structural",
        hooks=[0, 1],
        run_id="run_test",
        out_dir=out_dir,
        batch_size=2,
        input_file=jsonl_path,
        model=tiny_gptneox_model,
        expected_sha256=sha,
    )

    act_dir = out_dir / "run_test" / "structural"
    assert act_dir.exists()
    assert (act_dir / "manifest.json").exists()

    hs0_file = act_dir / "hs0.npy"
    hs1_file = act_dir / "hs1.npy"
    assert hs0_file.exists()
    assert hs1_file.exists()

    arr0 = np.load(hs0_file)
    arr1 = np.load(hs1_file)

    # Shape and dtype validation
    assert arr0.shape == (6, 256, 64)
    assert arr1.shape == (6, 256, 64)
    assert arr0.dtype == np.float32
    assert arr1.dtype == np.float32

    # Manifest checks
    assert manifest["N"] == 6
    assert manifest["hooks"] == [0, 1]
    assert manifest["input_sha256"] == sha
    assert manifest["per_array_sha256"]["hs0.npy"] == compute_file_sha256(hs0_file)
    assert manifest["per_array_sha256"]["hs1.npy"] == compute_file_sha256(hs1_file)
    assert manifest["model_revision"] == "random-init-test"


def test_e1_hs0_embedding_lookup_identity(tiny_gptneox_model: torch.nn.Module, tmp_path: Path):
    """hs[0] from embedding lookup equals hidden_states[0] from full forward pass."""
    wrapper = ModelWrapper(model=tiny_gptneox_model)
    dummy_input = torch.randint(10, 500, (4, 256), dtype=torch.long)

    # Pure embedding lookup
    emb_lookup = wrapper.embed_tokens(dummy_input)

    # Full forward pass with output_hidden_states=True
    with torch.no_grad():
        out = tiny_gptneox_model(dummy_input.to(wrapper.device), output_hidden_states=True)
    full_forward_hs0 = out.hidden_states[0].detach().cpu().to(torch.float32)

    assert torch.allclose(emb_lookup, full_forward_hs0, atol=1e-7), (
        "hs[0] from embedding lookup must match hidden_states[0] from full forward."
    )


def test_e1_record_order_preserved(tiny_gptneox_model: torch.nn.Module, tmp_path: Path):
    """Record order in the written arrays matches file order exactly."""
    jsonl_path = tmp_path / "order.jsonl"
    sha = make_synthetic_behavior_jsonl(jsonl_path, n_records=4, behavior="entities")
    out_dir = tmp_path / "runs" / "acts"

    extract_activations(
        behavior="entities",
        hooks=[0],
        run_id="run_order",
        out_dir=out_dir,
        batch_size=2,
        input_file=jsonl_path,
        model=tiny_gptneox_model,
        expected_sha256=sha,
    )

    arr0 = np.load(out_dir / "run_order" / "entities" / "hs0.npy")

    # Verify each row matches the individual embedding of that record's tokens
    wrapper = ModelWrapper(model=tiny_gptneox_model)
    with open(jsonl_path) as f:
        for idx, line in enumerate(f):
            rec = json.loads(line)
            tokens = torch.tensor([rec["token_ids"]], dtype=torch.long)
            expected = wrapper.embed_tokens(tokens)[0].numpy()
            assert np.allclose(arr0[idx], expected, atol=1e-7)


def test_e1_atomic_write_on_failure(tiny_gptneox_model: torch.nn.Module, tmp_path: Path):
    """Atomic write: a crash leaves no final npy or manifest files."""
    jsonl_path = tmp_path / "crash.jsonl"
    sha = make_synthetic_behavior_jsonl(jsonl_path, n_records=4, behavior="structural")
    out_dir = tmp_path / "runs" / "acts"

    with pytest.raises(RuntimeError, match="SIMULATED_CRASH"):
        extract_activations(
            behavior="structural",
            hooks=[0, 1],
            run_id="run_crash",
            out_dir=out_dir,
            batch_size=2,
            input_file=jsonl_path,
            model=tiny_gptneox_model,
            expected_sha256=sha,
            simulate_crash=True,
        )

    act_dir = out_dir / "run_crash" / "structural"
    # Ensure no final or tmp files remain
    if act_dir.exists():
        files = list(act_dir.iterdir())
        assert len(files) == 0, f"Expected clean directory after crash, found: {files}"


# ============================================================================
# E1: MUST-FAIL cases
# ============================================================================


def test_e1_must_fail_sha256_mismatch(tiny_gptneox_model: torch.nn.Module, tmp_path: Path):
    """MUST-FAIL: refuses when input file sha256 does not match expected checksum."""
    jsonl_path = tmp_path / "mismatch.jsonl"
    make_synthetic_behavior_jsonl(jsonl_path, n_records=4, behavior="structural")
    out_dir = tmp_path / "runs" / "acts"

    with pytest.raises(ValueError, match="sha256 mismatch"):
        extract_activations(
            behavior="structural",
            hooks=[0],
            run_id="run_mismatch",
            out_dir=out_dir,
            batch_size=2,
            input_file=jsonl_path,
            model=tiny_gptneox_model,
            expected_sha256="deadbeef" * 8,
        )


def test_e1_must_fail_invalid_token_count_255(tiny_gptneox_model: torch.nn.Module, tmp_path: Path):
    """MUST-FAIL: record with 255 tokens raises ValueError."""
    jsonl_path = tmp_path / "short.jsonl"
    sha = make_synthetic_behavior_jsonl(jsonl_path, n_records=2, behavior="structural", seq_len=255)
    out_dir = tmp_path / "runs" / "acts"

    with pytest.raises(ValueError, match="255 token_ids, expected exactly 256"):
        extract_activations(
            behavior="structural",
            hooks=[0],
            run_id="run_short",
            out_dir=out_dir,
            batch_size=2,
            input_file=jsonl_path,
            model=tiny_gptneox_model,
            expected_sha256=sha,
        )


def test_e1_must_fail_prohibited_dtype_bf16_or_fp16():
    """MUST-FAIL: any attempt to load bf16 or fp16 raises."""
    with pytest.raises(ValueError, match="Prohibited dtype"):
        ModelWrapper(torch_dtype=torch.float16)

    with pytest.raises(ValueError, match="Prohibited dtype"):
        ModelWrapper(torch_dtype=torch.bfloat16)


def test_e1_must_fail_existing_run_dir(tiny_gptneox_model: torch.nn.Module, tmp_path: Path):
    """MUST-FAIL: refuses to overwrite an existing non-empty run directory."""
    jsonl_path = tmp_path / "data.jsonl"
    sha = make_synthetic_behavior_jsonl(jsonl_path, n_records=4, behavior="structural")
    out_dir = tmp_path / "runs" / "acts"

    # First run succeeds
    extract_activations(
        behavior="structural",
        hooks=[0],
        run_id="run_exist",
        out_dir=out_dir,
        batch_size=2,
        input_file=jsonl_path,
        model=tiny_gptneox_model,
        expected_sha256=sha,
    )

    # Second run refuses
    with pytest.raises(FileExistsError, match="already exists and contains files"):
        extract_activations(
            behavior="structural",
            hooks=[0],
            run_id="run_exist",
            out_dir=out_dir,
            batch_size=2,
            input_file=jsonl_path,
            model=tiny_gptneox_model,
            expected_sha256=sha,
        )


def test_e1_must_fail_persistence_unset_constant(
    tiny_gptneox_model: torch.nn.Module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """MUST-FAIL: persistence extraction refuses with clear message when constant is unset."""
    jsonl_path = tmp_path / "persistence.jsonl"
    make_synthetic_behavior_jsonl(jsonl_path, n_records=4, behavior="persistence")
    out_dir = tmp_path / "runs" / "acts"

    monkeypatch.setitem(FROZEN_DATASET_SHA256, "persistence", None)

    with pytest.raises(ValueError, match="persistence sha256 constant is unset"):
        extract_activations(
            behavior="persistence",
            hooks=[0],
            run_id="run_persistence",
            out_dir=out_dir,
            batch_size=2,
            input_file=jsonl_path,
            model=tiny_gptneox_model,
        )


def test_r_x_extractor_refuses_any_behavior_with_none_sha(
    tiny_gptneox_model: torch.nn.Module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Gate R-X: Extractor refuses for ANY behavior whose frozen SHA is None."""
    jsonl_path = tmp_path / "data.jsonl"
    sha = make_synthetic_behavior_jsonl(jsonl_path, n_records=4, behavior="persistence")
    out_dir = tmp_path / "runs" / "acts"

    # 1. Extractor refuses when behavior has FROZEN_DATASET_SHA256 == None
    monkeypatch.setitem(FROZEN_DATASET_SHA256, "persistence", None)
    assert FROZEN_DATASET_SHA256.get("persistence") is None
    with pytest.raises(ValueError, match="constant is unset"):
        extract_activations(
            behavior="persistence",
            hooks=[0],
            run_id="run_rx_persistence",
            out_dir=out_dir,
            batch_size=2,
            input_file=jsonl_path,
            model=tiny_gptneox_model,
            expected_sha256=sha,
        )


@pytest.mark.parametrize("case", ["pass", "frozen", "missing-audit", "failed-audit", "different-audit", "different-input"])
def test_cli_requires_a_passing_audit_for_fresh_jsonl(
    case, tiny_gptneox_model, tmp_path, monkeypatch
):
    data = tmp_path / "fresh.jsonl"
    sha = make_synthetic_behavior_jsonl(data, n_records=2)
    frozen_sha = FROZEN_DATASET_SHA256["structural"]
    revision = "a" * 40
    monkeypatch.setattr(tiny_gptneox_model.config, "_commit_hash", revision)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: tiny_gptneox_model)
    audit = tmp_path / "audit.json"
    expected = "b" * 64 if case == "different-input" else sha
    audit.write_text(json.dumps({
        "jsonl_sha256": "c" * 64 if case == "different-audit" else expected,
        "errors": ["overlap"] if case == "failed-audit" else [],
    }), encoding="utf-8")
    out = tmp_path / "out"
    argv = [
        "extract", "--behavior", "structural", "--hooks", "0", "--run-id", "run",
        "--out-dir", str(out), "--batch-size", "2", "--input-file", str(data),
        "--model-revision", revision, "--device", "cpu",
    ]
    if case != "frozen":
        argv += ["--expected-sha256", expected]
        if case != "missing-audit":
            argv += ["--audit", str(audit)]
    monkeypatch.setattr(sys, "argv", argv)

    if case == "pass":
        main()
        manifest = json.loads((out / "run/structural/manifest.json").read_text())
        assert manifest["input_sha256"] == sha
        assert manifest["dataset_provenance"]["built_utc"] == "UNKNOWN"
        assert FROZEN_DATASET_SHA256["structural"] == frozen_sha
    elif case in {"frozen", "different-input"}:
        with pytest.raises(ValueError, match="Input file sha256 mismatch"):
            main()
        assert not out.exists()
    else:
        with pytest.raises(SystemExit, match="^2$"):
            main()
        assert not out.exists()


def test_r_git_extractor_git_fail_closed(monkeypatch: pytest.MonkeyPatch):
    """Gate R-GIT (extractor): with git failing, extract.get_git_info reports is_clean = False."""
    import subprocess

    def mock_check_output(*args, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=args[0])

    monkeypatch.setattr(subprocess, "check_output", mock_check_output)
    rev, is_clean = get_git_info()
    assert is_clean is False
    assert rev == "unknown"


def test_e1_must_fail_missing_hooks():
    """MUST-FAIL: missing or empty --hooks argument raises ValueError."""
    with pytest.raises(ValueError, match="--hooks argument is required"):
        parse_hooks_argument("")

    with pytest.raises(ValueError, match="--hooks argument is required"):
        parse_hooks_argument(None)

    with pytest.raises(ValueError, match="Invalid hook index"):
        parse_hooks_argument("0,invalid")


def test_e_rev_model_revision_validation(tmp_path: Path):
    """Gate E-REV: --model-revision missing / not 40-hex / mismatching _commit_hash / 'main' all refuse."""
    # 1. Missing model_revision on real model path
    with pytest.raises(ValueError, match="--model-revision is required for real runs"):
        ModelWrapper(model=None, model_revision=None)

    # 2. 'main' fallback is deleted and refused
    with pytest.raises(ValueError, match="disallowed; fallback to 'main' has been deleted"):
        ModelWrapper(model=None, model_revision="main")

    # 3. Non-40-hex revision is refused
    with pytest.raises(ValueError, match="must be a 40-hex commit sha"):
        ModelWrapper(model=None, model_revision="invalid_short_hash")

    # 4. Save tiny random GPTNeoX locally in a HF snapshots directory structure with a fake 40-hex commit hash
    fake_sha = "a" * 40
    model_dir = tmp_path / "models--fake--pythia" / "snapshots" / fake_sha
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = GPTNeoXConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=256,
        torch_dtype="float32",
    )
    model = GPTNeoXForCausalLM(cfg).to(torch.float32)
    model.save_pretrained(model_dir)

    # (a) Matching commit hash succeeds
    wrapped = ModelWrapper(model=None, model_name=str(model_dir), model_revision=fake_sha, device="cpu")
    assert wrapped.model_revision == fake_sha

    # (b) Mismatching commit hash refuses
    mismatch_sha = "b" * 40
    with pytest.raises(ValueError, match="Model config commit hash mismatch"):
        ModelWrapper(model=None, model_name=str(model_dir), model_revision=mismatch_sha, device="cpu")


def test_e_man_manifest_fields_and_unknown(tiny_gptneox_model: torch.nn.Module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Gate E-MAN: manifest contains every new field; UNKNOWN is written when a table entry is missing."""
    # The real langswitch entry is now filled (2026-11-11). Blank two fields here so the test still
    # exercises the "missing entry writes UNKNOWN" path instead of depending on the real table.
    import stsae.measure.extract as extract_mod
    blanked = dict(extract_mod.DATASET_PROVENANCE_TABLE["langswitch"])
    blanked["source_repo"] = ""
    blanked["built_utc"] = ""
    monkeypatch.setitem(extract_mod.DATASET_PROVENANCE_TABLE, "langswitch", blanked)
    jsonl_path = tmp_path / "langswitch.jsonl"
    sha = make_synthetic_behavior_jsonl(jsonl_path, n_records=6, behavior="langswitch")
    monkeypatch.setitem(FROZEN_DATASET_SHA256, "langswitch", sha)
    out_dir = tmp_path / "runs" / "acts"

    manifest = extract_activations(
        behavior="langswitch",
        hooks=[0],
        run_id="run_eman_test",
        out_dir=out_dir,
        batch_size=2,
        input_file=jsonl_path,
        model=tiny_gptneox_model,
        expected_sha256=sha,
    )

    # Manifest gains: model_repo, model_commit_sha, tokenizer, dataset_provenance
    assert "model_repo" in manifest
    assert "model_commit_sha" in manifest
    assert "tokenizer" in manifest
    assert "dataset_provenance" in manifest

    assert "name" in manifest["tokenizer"]
    assert "revision" in manifest["tokenizer"]

    prov = manifest["dataset_provenance"]
    required_keys = ("source_repo", "config", "split", "revision", "built_utc", "jsonl_sha256")
    for k in required_keys:
        assert k in prov

    # With the table entry blanked above, source_repo and built_utc are written as UNKNOWN
    assert prov["source_repo"] == "UNKNOWN"
    assert prov["built_utc"] == "UNKNOWN"
    assert prov["revision"] == "unpinned (streamed)"
    assert prov["jsonl_sha256"] == sha



def test_e_ovr_audited_override_claims_no_frozen_provenance(
    tiny_gptneox_model: torch.nn.Module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Gate E-OVR: an audited `--expected-sha256` override must not inherit the frozen
    dataset's provenance (#118).

    The five pinned fields describe the frozen file, so claiming them for a different
    input would put an unverified dataset's identity in a manifest. Writing UNKNOWN
    instead is what makes the runner's final mode refuse such a read.

    known answer: extracting the frozen input records the table's provenance.
    must fail: extracting an audited override records UNKNOWN for every pinned field
    while keeping the input's true sha.
    """
    import stsae.measure.extract as extract_mod

    jsonl_path = tmp_path / "structural.jsonl"
    sha = make_synthetic_behavior_jsonl(jsonl_path, n_records=6, behavior="structural")
    out_dir = tmp_path / "runs" / "acts"
    pinned = ("source_repo", "config", "split", "revision", "built_utc")

    # known answer: this file *is* the frozen input, so no override is involved.
    monkeypatch.setitem(FROZEN_DATASET_SHA256, "structural", sha)
    frozen = extract_activations(
        behavior="structural",
        hooks=[0],
        run_id="run_eovr_frozen",
        out_dir=out_dir,
        batch_size=2,
        input_file=jsonl_path,
        model=tiny_gptneox_model,
    )["dataset_provenance"]
    expected = dict(extract_mod.get_dataset_provenance("structural"), jsonl_sha256=sha)
    assert frozen == expected
    assert "UNKNOWN" not in frozen.values()

    # must fail: the same bytes, now an audited override of a different frozen constant.
    monkeypatch.setitem(FROZEN_DATASET_SHA256, "structural", "0" * 64)
    audited = extract_activations(
        behavior="structural",
        hooks=[0],
        run_id="run_eovr_audited",
        out_dir=out_dir,
        batch_size=2,
        input_file=jsonl_path,
        model=tiny_gptneox_model,
        expected_sha256=sha,
    )["dataset_provenance"]
    assert audited["jsonl_sha256"] == sha, "the override still records the input's true sha"
    for k in pinned:
        assert audited[k] == "UNKNOWN", k
    assert audited != frozen


def test_axbench_is_extractable_with_pinned_provenance_and_stays_out_of_the_freeze_table():
    """known answer: the control set has a pinned sha and no UNKNOWN provenance field, and the table the locked
    FREEZE files are compared against (run_behavior, final mode) is unchanged."""
    from stsae.measure.extract import (
        CONTROL_PROVENANCE_TABLE,
        DATASET_PROVENANCE_TABLE,
        DEFAULT_BEHAVIOR_FILENAMES,
        get_dataset_provenance,
    )

    assert "axbench" in ALLOWED_BEHAVIORS and FROZEN_DATASET_SHA256["axbench"] and "axbench" in DEFAULT_BEHAVIOR_FILENAMES
    assert "UNKNOWN" not in get_dataset_provenance("axbench").values()
    assert get_dataset_provenance("axbench")["jsonl_sha256"] == FROZEN_DATASET_SHA256["axbench"]
    assert set(DATASET_PROVENANCE_TABLE) == {"entities", "structural", "langswitch", "persistence"}
    assert set(CONTROL_PROVENANCE_TABLE) == {"axbench"}
