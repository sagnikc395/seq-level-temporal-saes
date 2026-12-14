import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import stsae.steer.run_stage2 as stage2
from stsae.data._hashing import compute_file_sha256
from stsae.steer.run_stage2 import _span_windows, run_stage2

MODEL_REVISION = "a" * 40


def test_span_windows_slices_activations_at_original_token_spans():
    activations = np.arange(2 * 8 * 2, dtype=np.float32).reshape(2, 8, 2)
    records = [{"span": [2, 4]}, {"span": [4, 5]}]

    windows = _span_windows(records, activations, K=3)

    torch.testing.assert_close(windows[0], torch.tensor(activations[0, 2:5]))
    torch.testing.assert_close(windows[1], torch.tensor(activations[1, 4:7]))


def test_span_windows_rejects_misaligned_rows():
    with pytest.raises(ValueError, match="match record count"):
        _span_windows([{"span": [1, 2]}], np.zeros((2, 8, 3)), K=2)


def test_stage2_runner_refuses_synthetic_results(tmp_path):
    records = tmp_path / "synthetic.jsonl"
    records.write_text(
        '{"text":"test","token_ids":[1,2],"span":[1,2],"label":true,'
        '"behavior":"fixture","doc_id":"d0","synthetic":true}\n'
    )

    with pytest.raises(ValueError, match="test-only"):
        run_stage2(
            records, tmp_path / "missing.npy", None, None, layer=8, model_revision=MODEL_REVISION,
            alphas=(0.0, 1.0), h3_alpha=1.0, baseline_run=tmp_path / "baseline",
        )


def test_stage2_runner_requires_a_pinned_model_revision():
    with pytest.raises(ValueError, match="pinned 40-character commit SHA"):
        run_stage2(
            "unused.jsonl", "unused.npy", None, None, layer=8, model_revision="main",
            alphas=(0.0, 1.0), h3_alpha=1.0,
        )


def test_stage2_runner_requires_the_preregistered_bootstrap_count():
    with pytest.raises(ValueError, match="at least 10000"):
        stage2._validate_run_settings(
            [{}], layer=8, K=4, alphas=(0.0, 1.0), h3_alpha=1.0,
            seeds=(0,), n_bootstrap=9_999,
        )


def _write_stage2_inputs(tmp_path):
    records = []
    for split in ("fit", "select", "test"):
        for label in (True, False):
            records.append({
                "text": f"{split} prompt {label}",
                "token_ids": list(range(32)),
                "span": [15, 18],
                "label": label,
                "behavior": "entities",
                "doc_id": f"{split}-{label}",
                "split": split,
            })
    records_path = tmp_path / "entities.jsonl"
    records_path.write_text("".join(json.dumps(row) + "\n" for row in records))
    activations_path = tmp_path / "acts" / "hs9.npy"
    activations_path.parent.mkdir()
    activations = np.arange(len(records) * 32 * 3, dtype=np.float32).reshape(len(records), 32, 3)
    np.save(activations_path, activations)
    (activations_path.parent / "manifest.json").write_text(json.dumps({
        "behavior": "entities",
        "input_sha256": compute_file_sha256(records_path),
        "per_array_sha256": {"hs9.npy": compute_file_sha256(activations_path)},
        "N": len(records),
        "hooks": [9],
        "model_name": "tiny-model",
        "model_revision": MODEL_REVISION,
    }))
    return records, activations, records_path, activations_path


def _tokenizer(records):
    token_ids_by_text = {record["text"]: record["token_ids"] for record in records}

    def tokenize(text, return_tensors):
        assert return_tensors == "pt"
        return {"input_ids": torch.tensor([token_ids_by_text[text]])}

    return tokenize


def _mock_stage2_components(monkeypatch, records):
    seen_layers = {
        "injection": [], "regeneration": [], "model": [], "scored_prompts": [],
        "prompt_token_ids": [],
    }
    monkeypatch.setattr(
        stage2, "diff_in_means_window",
        lambda _acts, _labels: SimpleNamespace(schedule=torch.ones(4, 3)),
    )
    monkeypatch.setattr(
        stage2, "diff_in_means_single",
        lambda _acts, _labels: SimpleNamespace(schedule=torch.ones(1, 3)),
    )
    monkeypatch.setattr(stage2, "_git_sha", lambda: "test-sha")
    monkeypatch.setattr(stage2, "check_judge_staged", lambda: "staged")

    def generate(_model, _tokenizer, prompts, spec, *, behavior, arm, seed,
                 alpha, output_dir, prompt_indices, prompt_token_ids, resume,
                 cache_namespace, checkpoint,
                 model_name, model_revision):
        seen_layers["model"].append((model_name, model_revision))
        seen_layers["prompt_token_ids"].extend(prompt_token_ids)
        if spec is not None:
            seen_layers["injection"].append(spec.layer)
        generated = [{
            "behavior": behavior,
            "arm": str(arm),
            "alpha": 0.0 if alpha is None else alpha,
            "seed": seed,
            "prompt_index": index,
            "prompt": prompt,
            "prompt_token_ids": token_ids,
            "completion": "completion",
            "model_name": model_name,
            "model_revision": model_revision,
        } for prompt, index, token_ids in zip(prompts, prompt_indices, prompt_token_ids)]
        path = Path(output_dir) / behavior / str(arm) / f"{0.0 if alpha is None else alpha}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write("".join(json.dumps(row) + "\n" for row in generated))
        return generated

    def score(row, cache_dir):
        seen_layers["scored_prompts"].append(row["prompt_index"])
        return {
            **row,
            "success": float(row["arm"] == "3" and row["alpha"] > 0),
            "fluency": 0.9,
            "judge_id": stage2.JUDGE_ID,
        }

    def score_many(rows, *, cache_dir, batch_size):
        assert len(rows) <= batch_size
        return [score(row, cache_dir) for row in rows]

    def regeneration(behavior, _layer, K, _alpha, _model, _examples,
                    _direction, *, seeds, n_bootstrap):
        seen_layers["regeneration"].append(_layer)
        return [{
            "tau": tau, "R_tau": 1.0, "ci_lo": 1.0, "ci_hi": 1.0,
            "null_lo": 0.0, "null_hi": 0.0, "mean_later_R": 1.0,
            "mean_later_ci_lo": 1.0, "mean_later_ci_hi": 1.0,
            "mean_later_null_lo": 0.0, "mean_later_null_hi": 0.0,
            "behavior": behavior, "seed": seed, "n_bootstrap": n_bootstrap,
        } for seed in seeds for tau in range(K)]

    monkeypatch.setattr(stage2, "generate_completions", generate)
    monkeypatch.setattr(stage2, "score_many", score_many)
    monkeypatch.setattr(stage2, "regeneration_profile", regeneration)
    return seen_layers


def test_stage2_runner_writes_matched_h2_and_h3_results_without_stretch_arm(
    tmp_path, monkeypatch,
):
    records, _activations, records_path, activations_path = _write_stage2_inputs(tmp_path)
    seen_layers = _mock_stage2_components(monkeypatch, records)
    model = nn.Linear(1, 1)

    arms, regeneration = run_stage2(
        records_path, activations_path, model, _tokenizer(records), layer=8,
        model_revision=MODEL_REVISION, alphas=(0.0, 1.0), h3_alpha=1.0,
        seeds=(0, 1), output_dir=tmp_path / "results", n_bootstrap=10_000,
    )

    assert {row["arm"] for row in arms} == {1, 2, 3, 4, 5, 8}
    assert set(seen_layers["injection"]) == {9}
    assert seen_layers["regeneration"] == [9]
    assert set(seen_layers["model"]) == {("tiny-model", MODEL_REVISION)}
    assert len(seen_layers["scored_prompts"]) == 44
    assert seen_layers["scored_prompts"].count(0) == 22
    assert seen_layers["scored_prompts"].count(1) == 22
    assert {row["seed"] for row in arms} == {0, 1}
    assert all(row["auc_delta"] == pytest.approx(0.5) for row in arms if row["arm"] == 3)
    prompting = [row for row in arms if row["arm"] == 8]
    assert len(prompting) == 2
    assert all(row["alpha"] == row["auc"] == "" for row in prompting)
    assert {row["tau"] for row in regeneration} == {0, 1, 2, 3}
    assert {row["n_bootstrap"] for row in regeneration} == {10_000}
    with (tmp_path / "results" / "arms.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == len(arms)
    with (tmp_path / "results" / "regeneration.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 8


def test_stage2_runner_rejects_model_revision_mismatch_before_generation(tmp_path):
    _records, _activations, records_path, activations_path = _write_stage2_inputs(tmp_path)
    manifest_path = activations_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model_revision"] = "b" * 40
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="model revisions do not match"):
        run_stage2(
            records_path, activations_path, nn.Linear(1, 1), _tokenizer(_records),
            layer=8, model_revision=MODEL_REVISION, alphas=(0.0, 1.0),
            h3_alpha=1.0, seeds=(0,), output_dir=tmp_path / "results",
            n_bootstrap=10_000,
        )


def test_stage2_runner_uses_frozen_token_ids_when_text_retokenizes_differently(tmp_path, monkeypatch):
    records, _activations, records_path, activations_path = _write_stage2_inputs(tmp_path)
    seen_layers = _mock_stage2_components(monkeypatch, records)

    def mismatched_tokenizer(_text, return_tensors):
        assert return_tensors == "pt"
        return {"input_ids": torch.tensor([[999]])}

    run_stage2(
        records_path, activations_path, nn.Linear(1, 1), mismatched_tokenizer,
        layer=8, model_revision=MODEL_REVISION, alphas=(0.0, 1.0),
        h3_alpha=1.0, seeds=(0,), output_dir=tmp_path / "results",
        n_bootstrap=10_000,
    )
    assert seen_layers["prompt_token_ids"]
    assert all(token_ids in [records[4]["token_ids"], records[5]["token_ids"]]
               for token_ids in seen_layers["prompt_token_ids"])


def test_stage2_runner_stops_when_the_judge_cannot_score_a_completion(tmp_path, monkeypatch):
    records, _activations, records_path, activations_path = _write_stage2_inputs(tmp_path)
    _mock_stage2_components(monkeypatch, records)
    monkeypatch.setattr(
        stage2, "score_many",
        lambda rows, **_kwargs: [
            {**row, "judge_error": "ValueError: invalid response"} for row in rows
        ],
    )
    output_dir = tmp_path / "results"

    with pytest.raises(RuntimeError, match="judge failed after retries.*invalid response"):
        run_stage2(
            records_path, activations_path, nn.Linear(1, 1), _tokenizer(records),
            layer=8, model_revision=MODEL_REVISION, alphas=(0.0, 1.0),
            h3_alpha=1.0, seeds=(0,), output_dir=output_dir, n_bootstrap=10_000,
        )

    assert not (output_dir / "arms.csv").exists()


def test_stage2_arm6_uses_matching_tsae_scale_and_drops_sink(tmp_path, monkeypatch):
    records, activations, records_path, activations_path = _write_stage2_inputs(tmp_path)
    _mock_stage2_components(monkeypatch, records)

    class Baseline(nn.Module):
        def __init__(self):
            super().__init__()
            self.W_dec = nn.Parameter(torch.ones(2, 3))
            self.inputs = []

        def encode(self, values, use_threshold):
            self.inputs.append(values.detach().clone())
            return torch.ones(1, 2, values.shape[1])

    baseline = Baseline()
    config = {
        "arm": "tsae",
        "data": {"layer": 9, "drop_sink": True, "pin": {"model_revision": MODEL_REVISION}},
    }
    monkeypatch.setattr(stage2, "load_run", lambda *_args, **_kwargs: (baseline, config))
    baseline_run = tmp_path / "baseline"
    baseline_run.mkdir()
    (baseline_run / "metrics.json").write_text(json.dumps({
        "arm": "tsae", "model_revision": MODEL_REVISION, "scale_c": 2.0,
    }))

    arms, _regeneration = run_stage2(
        records_path, activations_path, nn.Linear(1, 1), _tokenizer(records), layer=8,
        model_revision=MODEL_REVISION, alphas=(0.0, 1.0), h3_alpha=1.0,
        seeds=(0,), baseline_run=baseline_run, output_dir=tmp_path / "results",
        n_bootstrap=10_000,
    )

    assert 6 in {row["arm"] for row in arms}
    assert len(baseline.inputs) == 2
    torch.testing.assert_close(
        baseline.inputs[0], torch.from_numpy(activations[2, 1:]).unsqueeze(0) * 2.0,
    )


def test_stage2_runner_rejects_a_document_split_across_fit_and_test(tmp_path):
    records, _activations, records_path, activations_path = _write_stage2_inputs(tmp_path)
    records[4]["doc_id"] = records[0]["doc_id"]
    records_path.write_text("".join(json.dumps(row) + "\n" for row in records))
    manifest_path = activations_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["input_sha256"] = compute_file_sha256(records_path)
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="appears in multiple data splits"):
        run_stage2(
            records_path, activations_path, nn.Linear(1, 1), object(),
            layer=8, model_revision=MODEL_REVISION, alphas=(0.0, 1.0),
            h3_alpha=1.0, seeds=(0,), output_dir=tmp_path / "results",
            n_bootstrap=10_000,
        )
