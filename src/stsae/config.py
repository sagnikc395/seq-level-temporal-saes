"""Shared experiment configuration constants."""

from types import MappingProxyType


DEFAULT_BEHAVIOR_FILENAMES = {
    "entities": "multitoken_entity_v2.jsonl",
    "structural": "structural_v1.jsonl",
    "langswitch": "language_switch_v2.jsonl",
    "persistence": "persistence_v3.jsonl",
    "axbench": "axbench_concept_v3.jsonl",
}

# Config resolution also runs on login nodes without PyTorch.
PINNABLE_FIELDS = ("model_name", "model_revision", "dataset", "dataset_revision")


ARMS = MappingProxyType(
    {
        "single": 1,
        "repeated_single": 2,
        "window": 3,
        "first_slice": 4,
        "later_slices": 5,
        "baseline_feature": 6,
        "conv_kernel": 7,
        "prompting": 8,
    }
)
