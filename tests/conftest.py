from __future__ import annotations

import importlib.util
import re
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


# --- Stage 1: tests that need gitignored data or the spaCy model -------------------------------
# Some Stage 1 tests read data/behaviors/*.jsonl|json (gitignored) or the spaCy model en_core_web_sm.
# On a fresh checkout (CI, a reviewer) those files do not exist. If a test FAILS only because such a
# resource is absent, report it as SKIPPED with the reason. A failure while the resource is present is
# never turned into a skip, and a skip is not a pass: the PR states which tests were skipped without data.
_MISSING_RE = re.compile(r"(data/behaviors/[\w.\-]+|en_core_web_sm)")
_MISSING_WORDS = ("not found", "Missing", "No such file", "Can't find model")
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _absent_resource(message: str) -> str | None:
    if not any(w in message for w in _MISSING_WORDS):
        return None
    for m in _MISSING_RE.finditer(message):
        name = m.group(1)
        if name == "en_core_web_sm":
            if importlib.util.find_spec("en_core_web_sm") is None:
                return name
        elif not (_REPO_ROOT / name).exists():
            return name
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.failed and call.excinfo is not None and rep.when in ("setup", "call"):
        missing = _absent_resource(call.excinfo.exconly())
        if missing:
            rep.outcome = "skipped"
            rep.longrepr = (str(item.fspath), item.location[1] or 0, f"Skipped: needs gitignored resource not present here: {missing}")


# The schema fixtures and dummy runs live here, not under results/: results/ holds
# only measured numbers, so nothing fake can be mistaken for a result (#6).
FIXTURE_RESULTS = Path(__file__).parent / "fixtures" / "results"
