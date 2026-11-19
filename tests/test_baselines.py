import math

import pytest
import torch
from safetensors.torch import save_file

from stsae.models.tsae import TSAE, TSAEConfig
from stsae.steer.arms import build_schedule
from stsae.steer.baselines import load_baseline_dictionary, select_feature
from stsae.train.loop import save_dictionary


def _checkpoint(path, directions, layer=8):
    save_file({"W_dec": directions}, str(path), metadata={"layer": str(layer)})
    return path


def test_validation_selection_loads_and_builds_the_checkpoint_direction(tmp_path):
    activations = torch.tensor(
        [[0.0, 3.0], [0.0, 4.0], [0.0, 0.0], [0.0, 1.0]]
    )
    labels = torch.tensor([1, 1, 0, 0])
    directions = torch.tensor([[[1.0, 0.0]], [[3.0, 4.0]]])
    checkpoint = _checkpoint(tmp_path / "dictionary.safetensors", directions)

    feature_index = select_feature(activations, labels, split="validation")
    loaded = load_baseline_dictionary(checkpoint, target_layer=8, d_model=2)
    schedule = build_schedule(
        6,
        alpha=5 * math.sqrt(2),
        K=2,
        dictionary=loaded,
        feature_index=feature_index,
    )

    assert feature_index == 1
    torch.testing.assert_close(schedule, torch.tensor([[3.0, 4.0], [3.0, 4.0]]))


def test_tsae_checkpoint_layer_is_saved_and_loaded_for_the_target_model(tmp_path):
    model = TSAE(TSAEConfig(d_model=2, n_atoms=3, k=1, k_aux=0))
    save_dictionary(
        model,
        tmp_path,
        {"arm": "tsae", "seed": 7, "data": {"layer": 8}},
    )

    loaded = load_baseline_dictionary(
        tmp_path / "dictionary.safetensors", target_layer=8, d_model=2
    )

    torch.testing.assert_close(loaded, model.W_dec.detach())


def test_checkpoint_from_a_different_layer_is_rejected(tmp_path):
    checkpoint = _checkpoint(
        tmp_path / "dictionary.safetensors", torch.ones(2, 1, 3), layer=12
    )

    with pytest.raises(ValueError, match="does not match target layer"):
        load_baseline_dictionary(checkpoint, target_layer=8, d_model=3)


def test_checkpoint_with_a_different_model_width_is_rejected(tmp_path):
    checkpoint = _checkpoint(
        tmp_path / "dictionary.safetensors", torch.ones(2, 1, 3)
    )

    with pytest.raises(ValueError, match="does not match target d_model"):
        load_baseline_dictionary(checkpoint, target_layer=8, d_model=2)


def test_test_split_cannot_select_the_arm_six_feature():
    with pytest.raises(ValueError, match="held-out validation split"):
        select_feature(torch.ones(4, 2), torch.tensor([1, 1, 0, 0]), split="test")
