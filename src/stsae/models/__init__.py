"""Model zoo and the config -> module factory."""

from __future__ import annotations

from typing import Any

from .conv_sae import ConvSAE, ConvSAEConfig, SAEOutput
from .sae import BatchTopKSAE, BatchTopKSAEConfig
from .tsae import TSAE, TSAEConfig

ARMS = {
    "batchtopk": (BatchTopKSAE, BatchTopKSAEConfig),
    "tsae": (TSAE, TSAEConfig),
    "conv": (ConvSAE, ConvSAEConfig),
}


def build_model(arm: str, d_model: int, **kwargs: Any):
    """``arm`` is one of ``batchtopk`` / ``tsae`` / ``conv``.

    Unknown keys are dropped so one flat YAML block can configure every arm.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {sorted(ARMS)}")
    cls, cfg_cls = ARMS[arm]
    fields = set(cfg_cls.__dataclass_fields__)
    cfg = cfg_cls(d_model=d_model, **{k: v for k, v in kwargs.items() if k in fields})
    return cls(cfg)


__all__ = [
    "ARMS",
    "BatchTopKSAE",
    "BatchTopKSAEConfig",
    "ConvSAE",
    "ConvSAEConfig",
    "SAEOutput",
    "TSAE",
    "TSAEConfig",
    "build_model",
]
