from types import SimpleNamespace
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.figures.stage2_regeneration import render
from stsae.steer.regeneration import regeneration_profile, write_regeneration_results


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
    assert all(row["null_lo"] <= 0 <= row["null_hi"] for row in rows)
    csv_path = write_regeneration_results(
        rows,
        "fixture",
        tmp_path / "results/stage2/regeneration.csv",
    )
    figures = render(tmp_path / "results", tmp_path / "figures")

    assert csv_path.exists()
    assert figures == [tmp_path / "figures/copy_forward.png"]
    assert figures[0].stat().st_size > 0


def test_profile_rejects_a_random_null_that_excludes_zero(monkeypatch):
    import stsae.steer.regeneration as regeneration

    monkeypatch.setattr(
        regeneration,
        "random_direction_null",
        lambda changes, seed=0: torch.ones(changes.shape[:2]),
    )
    direction = torch.tensor([[1.0, 0.0], [1.0, 0.0]])

    with pytest.raises(ValueError, match="random-direction null excludes zero"):
        regeneration.regeneration_profile(
            "copy_forward",
            1,
            2,
            1.0,
            model=TinyLM(2),
            examples=_examples(4),
            window_direction=direction,
            seed=12,
            n_bootstrap=100,
        )
