import csv
from types import SimpleNamespace
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stsae.steer.regeneration import (
    regeneration_profile,
    shuffled_direction_null,
    write_regeneration_results,
)


class CopyForward(nn.Module):
    def forward(self, hidden):
        output = hidden.clone()
        output[:, 1:] += hidden[:, :-1]
        return output


class TinyLM(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity(), CopyForward()])
        self.gpt_neox = SimpleNamespace(layers=self.layers)
        self.d_model = d_model

    def forward(self, input_ids, output_hidden_states=False):
        hidden = torch.nn.functional.one_hot(input_ids, num_classes=self.d_model).float()
        states = [hidden]
        for layer in self.layers:
            hidden = layer(hidden)
            states.append(hidden)
        return SimpleNamespace(hidden_states=tuple(states))


def _examples(count):
    return [
        {
            "text": f"example {i}",
            "token_ids": [0, 1, 0],
            "span": [1, 2],
            "label": bool(i % 2),
            "behavior": "copy_forward",
            "doc_id": str(i),
        }
        for i in range(count)
    ]


def test_copy_forward_profile_has_known_alignment_and_renders_with_null_band(tmp_path):
    d_model = 128
    direction = torch.zeros(2, d_model)
    direction[:, 0] = 1
    rows = regeneration_profile(
        "copy_forward",
        1,
        2,
        1.0,
        model=TinyLM(d_model),
        examples=_examples(128),
        window_direction=direction,
        seed=12,
        n_bootstrap=500,
    )

    assert [row["tau"] for row in rows] == [0, 1]
    assert all(row["R_tau"] == pytest.approx(1.0) for row in rows)
    assert all(row["mean_later_R"] == pytest.approx(1.0) for row in rows)
    assert all(row["mean_later_ci_lo"] == pytest.approx(1.0) for row in rows)
    assert all(row["mean_later_null_hi"] == pytest.approx(1.0) for row in rows)
    csv_path = write_regeneration_results(
        rows,
        "fixture",
        tmp_path / "results/stage2/regeneration.csv",
    )
    assert csv_path.exists()


def test_direction_shuffle_null_uses_the_measured_slices():
    changes = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]])
    directions = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    permutation = torch.randperm(3, generator=torch.Generator().manual_seed(4))
    if torch.equal(permutation, torch.arange(3)):
        permutation = permutation.roll(1)
    expected = torch.nn.functional.cosine_similarity(
        changes, directions[permutation].unsqueeze(0), dim=-1,
    )
    torch.testing.assert_close(shuffled_direction_null(changes, directions, seed=4), expected)
    with pytest.raises(ValueError, match="shapes"):
        shuffled_direction_null(changes, directions[:2])


def test_regeneration_observed_interval_does_not_count_seeds_as_replicates():
    direction = torch.zeros(2, 128)
    direction[0, 0] = 1.0
    direction[1, 1] = 1.0

    examples = _examples(128)
    one_seed = regeneration_profile(
        "copy_forward", 1, 2, 1.0, TinyLM(128), examples, direction,
        seeds=(2,), n_bootstrap=500,
    )
    rows = regeneration_profile(
        "copy_forward", 1, 2, 1.0, TinyLM(128), examples, direction,
        seeds=(2, 3), n_bootstrap=500,
    )

    assert {(row["seed"], row["tau"]) for row in rows} == {
        (2, 0), (2, 1), (3, 0), (3, 1),
    }
    assert all(row["mean_later_R"] == pytest.approx(0.0) for row in rows)
    assert all(row["mean_later_ci_lo"] == pytest.approx(0.0) for row in rows)
    assert all(row["mean_later_ci_hi"] == pytest.approx(0.0) for row in rows)
    assert {
        (row["mean_later_ci_lo"], row["mean_later_ci_hi"])
        for row in one_seed
    } == {
        (row["mean_later_ci_lo"], row["mean_later_ci_hi"])
        for row in rows
    }
    assert all(row["mean_later_null_lo"] <= row["mean_later_null_hi"] for row in rows)
    with pytest.raises(ValueError, match="unique seed"):
        regeneration_profile(
            "copy_forward", 1, 2, 1.0, TinyLM(128), _examples(4), direction,
            seeds=(2, 2), n_bootstrap=100,
        )


def test_regeneration_writer_replaces_stale_seeds_for_a_rerun_behavior(tmp_path):
    path = tmp_path / "regeneration.csv"
    rows = regeneration_profile(
        "copy_forward", 1, 2, 1.0, TinyLM(128), _examples(4),
        torch.nn.functional.one_hot(torch.zeros(2, dtype=torch.long), 128).float(),
        seed=0, n_bootstrap=100,
    )
    other_behavior = [dict(row, behavior="other") for row in rows]
    stale_seed = [dict(row, seed=1) for row in rows]
    write_regeneration_results(rows + stale_seed + other_behavior, "first", path)

    write_regeneration_results(rows, "second", path)

    with path.open(newline="") as stream:
        written = list(csv.DictReader(stream))
    assert {(row["behavior"], row["seed"]) for row in written} == {
        ("copy_forward", "0"), ("other", "0"),
    }
