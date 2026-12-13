import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from stsae.steer.generate import generate_completions
from stsae.steer.inject import InjectionSpec


class TinyTokenizer:
    def __call__(self, _prompt, return_tensors):
        assert return_tensors == "pt"
        return {"input_ids": torch.tensor([[0]])}

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(str(token_id) for token_id in token_ids)


class TinyGenerator:
    def __init__(self):
        self.gpt_neox = SimpleNamespace(layers=nn.ModuleList([nn.Identity()]))
        self.device = torch.device("cpu")
        self.training = False

    def eval(self):
        self.training = False
        return self

    def train(self, mode=True):
        self.training = mode
        return self

    def generate(self, input_ids, max_new_tokens, **_kwargs):
        tokens = input_ids
        hidden = self.gpt_neox.layers[0](torch.nn.functional.one_hot(tokens, num_classes=2).float())
        for step in range(max_new_tokens):
            next_token = torch.multinomial(hidden[:, -1].softmax(-1), 1)
            tokens = torch.cat((tokens, next_token), dim=1)
            if step + 1 < max_new_tokens:
                hidden = self.gpt_neox.layers[0](torch.nn.functional.one_hot(next_token, num_classes=2).float())
        return tokens


def test_generation_is_seeded_and_replaces_duplicate_seeded_rows(tmp_path):
    model = TinyGenerator()
    tokenizer = TinyTokenizer()
    spec = InjectionSpec(layer=1, start=1, schedule=torch.tensor([[1.0, 0.0]]), alpha=1.0)

    first = generate_completions(
        model, tokenizer, "prompt", spec, behavior="demo", arm=1, seed=42,
        output_dir=tmp_path, max_new_tokens=5,
    )
    second = generate_completions(
        model, tokenizer, "prompt", spec, behavior="demo", arm=1, seed=42,
        output_dir=tmp_path, max_new_tokens=5,
    )

    assert first[0]["completion_token_ids"] == [0, 0, 0, 0, 0]
    assert second == first
    assert first[0]["completion"] == "0 0 0 0 0"
    assert first[0]["alpha"] == 1.0
    saved = tmp_path / "demo" / "1" / "1.0.jsonl"
    assert len(saved.read_text().splitlines()) == 1


def test_generation_rejects_an_empty_prompt(tmp_path):
    with pytest.raises(ValueError, match="nonempty strings"):
        generate_completions(
            TinyGenerator(), TinyTokenizer(), "  ", None, behavior="demo", arm=8,
            seed=0, output_dir=tmp_path,
        )


def test_generation_rejects_an_alpha_that_disagrees_with_its_schedule(tmp_path):
    spec = InjectionSpec(layer=1, start=0, schedule=torch.ones(1, 2), alpha=1.0)
    with pytest.raises(ValueError, match="match the injection spec"):
        generate_completions(
            TinyGenerator(), TinyTokenizer(), "prompt", spec, behavior="demo", arm=1,
            seed=0, alpha=0.5, output_dir=tmp_path,
        )


def test_generation_preserves_stable_prompt_indices_and_input_tokens(tmp_path):
    rows = generate_completions(
        TinyGenerator(), TinyTokenizer(), ["first", "second"], None,
        behavior="demo", arm=8, seed=0, output_dir=tmp_path,
        prompt_indices=[8, 3],
    )
    assert [row["prompt_index"] for row in rows] == [8, 3]
    assert all(row["prompt_token_ids"] == [0] for row in rows)
    saved = tmp_path / "demo" / "8" / "0.0.jsonl"
    assert {row["prompt_index"] for row in map(json.loads, saved.read_text().splitlines())} == {3, 8}


def test_generation_records_the_pinned_model_revision(tmp_path):
    row = generate_completions(
        TinyGenerator(), TinyTokenizer(), "prompt", None,
        behavior="demo", arm=8, seed=0, output_dir=tmp_path,
        model_name="tiny-model", model_revision="a" * 40,
    )[0]

    assert row["model_name"] == "tiny-model"
    assert row["model_revision"] == "a" * 40


def test_generation_sampling_is_stable_when_prompts_are_grouped_differently(tmp_path):
    model = TinyGenerator()
    tokenizer = TinyTokenizer()
    grouped = generate_completions(
        model, tokenizer, ["first", "second"], None,
        behavior="demo", arm=8, seed=42, output_dir=tmp_path / "grouped",
        max_new_tokens=8, prompt_indices=[3, 8],
    )
    alone = generate_completions(
        model, tokenizer, "second", None,
        behavior="demo", arm=8, seed=42, output_dir=tmp_path / "alone",
        max_new_tokens=8, prompt_indices=[8],
    )

    assert alone[0]["completion_token_ids"] == grouped[1]["completion_token_ids"]


def test_generation_rejects_duplicate_prompt_indices(tmp_path):
    with pytest.raises(ValueError, match="unique nonnegative integers"):
        generate_completions(
            TinyGenerator(), TinyTokenizer(), ["first", "second"], None,
            behavior="demo", arm=8, seed=0, output_dir=tmp_path,
            prompt_indices=[1, 1],
        )

    with pytest.raises(ValueError, match="nonnegative integers"):
        generate_completions(
            TinyGenerator(), TinyTokenizer(), "first", None,
            behavior="demo", arm=8, seed=0, output_dir=tmp_path,
            prompt_indices=[-1],
        )

    with pytest.raises(ValueError, match="seed must be a nonnegative integer"):
        generate_completions(
            TinyGenerator(), TinyTokenizer(), "first", None,
            behavior="demo", arm=8, seed=-1, output_dir=tmp_path,
        )
