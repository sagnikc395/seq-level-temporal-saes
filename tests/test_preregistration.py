"""The #5 gate: PREREGISTRATION.md says pass from fail, and says it in columns.

Known answer: each of H1-H4 has exactly one row marked ``**primary**``, and
every ``results/stage*/*.csv:column`` the document decides on appears in the
column registry (section 8).  Must-fail: a threshold naming a column that is
not in the registry is rejected, with the column named.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

DOC = Path(__file__).resolve().parents[1] / "PREREGISTRATION.md"

HYPOTHESES = ("H1", "H2", "H3", "H4")
ROLES = ("primary", "secondary", "descriptive", "gate")
# `results/stage1/gap.csv:G`
REF = re.compile(r"`(results/stage\d/[\w.]+\.csv):(\w+)`")
REGISTRY_ROW = re.compile(r"^\|\s*`(results/stage\d/[\w.]+\.csv)`\s*\|\s*`(\w+)`\s*\|")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _role(line: str) -> str | None:
    cells = _cells(line)
    if not cells:
        return None
    first = cells[0].strip("*").lower()
    return next((r for r in ROLES if first.startswith(r)), None)


def check(text: str) -> tuple[dict[str, int], set[tuple[str, str]]]:
    """Return (primary count per hypothesis, registry).  Raises on an
    unevaluable threshold."""
    registry: set[tuple[str, str]] = set()
    in_registry = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_registry = "Column registry" in line
        if in_registry:
            m = REGISTRY_ROW.match(line)
            if m:
                registry.add((m.group(1), m.group(2)))

    primaries = dict.fromkeys(HYPOTHESES, 0)
    section: str | None = None
    unknown: list[tuple[str, str]] = []
    in_registry = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_registry = "Column registry" in line
            section = next((h for h in HYPOTHESES if h in line), None)
        if in_registry or not line.startswith("|"):
            continue
        role = _role(line)
        refs = REF.findall(line)
        if role is None and not refs:
            continue
        if role == "primary" and section is not None:
            primaries[section] += 1
        unknown += [r for r in refs if tuple(r) not in registry]

    if unknown:
        named = ", ".join(f"{f}:{c}" for f, c in sorted(set(unknown)))
        raise ValueError(f"threshold names a column outside the registry: {named}")
    return primaries, registry


def test_every_hypothesis_has_exactly_one_primary_metric():
    primaries, _ = check(DOC.read_text())
    assert primaries == dict.fromkeys(HYPOTHESES, 1), primaries


def test_every_threshold_reads_from_a_registered_column():
    _, registry = check(DOC.read_text())
    # the registry itself is non-trivial, so the check above cannot pass vacuously
    assert len(registry) > 40
    assert ("results/stage1/gap.csv", "G") in registry


def test_amendment_log_and_go_no_go_number_are_present():
    text = DOC.read_text()
    assert "## 10. Amendment log" in text
    assert re.search(r"`ρ\s*≥\s*0\.10`", text), "go/no-go must be a number"


def test_unregistered_column_is_rejected_naming_the_column():
    planted = DOC.read_text() + (
        "\n## H2 addendum\n"
        "| Role | Metric | Column | Threshold |\n"
        "|---|---|---|---|\n"
        "| **primary** | vibes | `results/stage2/arms.csv:vibes` | big enough |\n"
    )
    with pytest.raises(ValueError, match=r"results/stage2/arms\.csv:vibes"):
        check(planted)


def test_two_primaries_for_one_hypothesis_is_caught():
    planted = DOC.read_text() + (
        "\n## H3 addendum\n"
        "| Role | Metric | Column | Threshold |\n"
        "|---|---|---|---|\n"
        "| **primary** | a second primary | `results/stage2/regeneration.csv:R_tau` | ≥ 0 |\n"
    )
    primaries, _ = check(planted)
    assert primaries["H3"] == 2
