from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from stsae.steer.inject import InjectionSpec, injection_hook, rescale_to_alpha


class TinyGenerator:
    """A two-feature causal generator that calls its block in cached chunks."""

    def __init__(self, layers: int = 1):
        self.gpt_neox = SimpleNamespace(layers=nn.ModuleList([nn.Identity() for _ in range(layers)]))

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, generator: torch.Generator) -> torch.Tensor:
        tokens = input_ids
        hidden = torch.nn.functional.one_hot(tokens, num_classes=2).float()
        hidden = self.gpt_neox.layers[0](hidden)
        for step in range(max_new_tokens):
            next_token = torch.multinomial(hidden[:, -1].softmax(-1), 1, generator=generator)
            tokens = torch.cat((tokens, next_token), dim=1)
            if step + 1 < max_new_tokens:
                hidden = torch.nn.functional.one_hot(next_token, num_classes=2).float()
                hidden = self.gpt_neox.layers[0](hidden)
        return tokens


def test_rescale_to_alpha_sets_the_schedule_frobenius_norm():
    schedule = torch.tensor([[3.0, 4.0], [0.0, 0.0]])

    scaled = rescale_to_alpha(schedule, 2.0)

    torch.testing.assert_close(scaled, torch.tensor([[1.2, 1.6], [0.0, 0.0]]))
    torch.testing.assert_close(scaled.norm(), torch.tensor(2.0))


def test_injection_changes_only_the_target_activation_by_alpha():
    model = TinyGenerator()
    block = model.gpt_neox.layers[0]
    hidden = torch.randn(1, 3, 2)
    alpha = 0.75
    spec = InjectionSpec(layer=1, start=1, schedule=torch.tensor([[alpha, 0.0]]), alpha=alpha)

    with injection_hook(model, spec, sequence_length=3):
        actual = block(hidden)

    expected = hidden.clone()
    expected[:, 1, 0] += alpha
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cached_decode_applies_each_slice_at_its_absolute_position():
    model = TinyGenerator()
    block = model.gpt_neox.layers[0]
    spec = InjectionSpec(
        layer=1,
        start=1,
        schedule=torch.tensor([[1.0, 0.0], [0.0, 2.0]]),
        alpha=5**0.5,
    )

    with injection_hook(model, spec, sequence_length=4):
        prefill = block(torch.zeros(1, 2, 2))
        decode_1 = block(torch.zeros(1, 1, 2))
        decode_2 = block(torch.zeros(1, 1, 2))

    torch.testing.assert_close(prefill[0, 1], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(decode_1[0, 0], torch.tensor([0.0, 2.0]))
    torch.testing.assert_close(decode_2, torch.zeros_like(decode_2))


def test_zero_strength_injection_preserves_seeded_generation():
    model = TinyGenerator()
    prompt = torch.tensor([[0, 1]])
    spec = InjectionSpec(layer=1, start=2, schedule=torch.tensor([[1.0, 0.0]]), alpha=0.0)

    clean = model.generate(prompt, 4, torch.Generator().manual_seed(23))
    with injection_hook(model, spec, sequence_length=6):
        steered = model.generate(prompt, 4, torch.Generator().manual_seed(23))

    assert torch.equal(steered, clean)


def test_injection_rejects_schedule_longer_than_remaining_sequence():
    model = TinyGenerator()
    spec = InjectionSpec(layer=1, start=2, schedule=torch.ones(2, 2), alpha=1.0)

    with pytest.raises(ValueError, match="remaining sequence"):
        with injection_hook(model, spec, sequence_length=3):
            pass


def test_injection_rejects_layer_outside_model():
    model = TinyGenerator(layers=1)
    spec = InjectionSpec(layer=2, start=0, schedule=torch.ones(1, 2), alpha=1.0)

    with pytest.raises(ValueError, match="outside the model"):
        with injection_hook(model, spec, sequence_length=1):
            pass


def test_context_removes_hook_when_generation_raises():
    model = TinyGenerator()
    block = model.gpt_neox.layers[0]
    spec = InjectionSpec(layer=1, start=0, schedule=torch.tensor([[1.0, 0.0]]), alpha=1.0)
    hidden = torch.zeros(1, 1, 2)

    with pytest.raises(RuntimeError, match="generation failed"):
        with injection_hook(model, spec, sequence_length=1):
            assert len(block._forward_hooks) == 1
            raise RuntimeError("generation failed")

    assert not block._forward_hooks
    torch.testing.assert_close(block(hidden), hidden)


def test_rescaling_zero_schedule_to_positive_norm_fails():
    with pytest.raises(ValueError, match="zero schedule"):
        rescale_to_alpha(torch.zeros(2, 3), 1.0)
