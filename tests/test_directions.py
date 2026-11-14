from __future__ import annotations

import pytest
import torch

from stsae.steer.directions import cached_directions, diff_in_means_single, diff_in_means_window


def planted_windows():
    generator = torch.Generator().manual_seed(7)
    offset = torch.tensor([[1.0, 0, 0, 0, 0, 0], [0, 2.0, 0, 0, 0, 0],
                           [0, 0, 3.0, 0, 0, 0], [0, 0, 0, 4.0, 0, 0]])
    negative = torch.randn(100, 4, 6, generator=generator)
    activations = torch.stack((negative + offset, negative), dim=1).flatten(0, 1)
    labels = torch.tensor([True, False]).repeat(100)
    return activations, labels, offset


def test_window_direction_recovers_planted_offset_and_sample_counts():
    activations, labels, offset = planted_windows()

    estimate = diff_in_means_window(activations, labels)

    torch.testing.assert_close(estimate.schedule, offset, atol=1e-6, rtol=1e-6)
    assert estimate.n_positive == 100
    assert estimate.n_negative == 100
    assert torch.all(torch.nn.functional.cosine_similarity(estimate.schedule, offset, dim=-1) > 0.95)
    torch.testing.assert_close(estimate.split_half_cosine, torch.ones(4), atol=1e-6, rtol=1e-6)


def test_single_direction_is_first_window_slice_with_shape_one_by_d():
    activations, labels, offset = planted_windows()

    estimate = diff_in_means_single(activations, labels)

    assert estimate.schedule.shape == (1, 6)
    torch.testing.assert_close(estimate.schedule[0], offset[0])
    assert estimate.n_positive == 100 and estimate.n_negative == 100


def test_direction_requires_minimum_positive_examples():
    activations, labels, _ = planted_windows()

    with pytest.raises(ValueError, match="at least 100 positive"):
        diff_in_means_window(activations[:198], labels[:198])


def test_direction_rejects_all_positive_labels():
    activations, labels, _ = planted_windows()

    with pytest.raises(ValueError, match="at least one negative"):
        diff_in_means_window(activations[labels], torch.ones(100, dtype=torch.bool))


def test_cached_direction_round_trips_under_behavior_layer_k_split_key(tmp_path):
    activations, labels, offset = planted_windows()
    first = cached_directions(activations, labels, tmp_path, behavior="rhyme", layer=8, split="fit")
    changed = cached_directions(activations + 10, labels, tmp_path, behavior="rhyme", layer=8, split="fit")

    torch.testing.assert_close(first.schedule, offset)
    torch.testing.assert_close(changed.schedule, first.schedule)
    assert (tmp_path / "rhyme-layer8-K4-fit.pt").exists()


def test_split_half_check_requires_both_labels_in_each_half():
    labels = torch.tensor([True, False])
    activations = torch.randn(2, 2, 3)

    with pytest.raises(ValueError, match="both labels in each half"):
        diff_in_means_window(activations, labels, min_positives=1)
