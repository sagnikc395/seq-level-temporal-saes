from __future__ import annotations

from pathlib import Path

import pytest
import torch

from stsae.data.activations import load_fixture

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_acts.npz"


@pytest.fixture(scope="session")
def tiny_batch() -> dict:
    """``acts``, ``token_ids``, ``doc_id`` plus the provenance fields (#1)."""
    if not FIXTURE.exists():
        pytest.skip(f"missing {FIXTURE}; run scripts/make_fixture.py")
    return load_fixture(FIXTURE)


@pytest.fixture(scope="session")
def tiny_acts(tiny_batch) -> torch.Tensor:
    return tiny_batch["acts"]


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
