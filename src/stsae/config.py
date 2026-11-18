"""Shared experiment configuration constants."""

from types import MappingProxyType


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
