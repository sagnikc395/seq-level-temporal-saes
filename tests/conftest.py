from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_acts.npz"


@pytest.fixture(scope="session")
def tiny_acts() -> torch.Tensor:
    if not FIXTURE.exists():
        pytest.skip(f"missing {FIXTURE}; run scripts/make_fixture.py")
    return torch.from_numpy(np.load(FIXTURE)["acts"].astype(np.float32))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
