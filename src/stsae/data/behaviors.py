"""The frozen behavior-record schema shared by Stage 1 and Stage 2
(PLAN.md 6, contract 3).

One record per example, one JSON object per line in ``data/behaviors/<behavior>.jsonl``::

    {text, token_ids, span: [start, end], label, behavior, doc_id}

``span`` is a half-open token range into ``token_ids``: ``0 <= start < end <= len(token_ids)``.
Extra keys are allowed and passed through untouched (the Stage 1 builders add
pair ids, splits, entity metadata); the six keys above are the contract.

Stage 1 produces these files, Stage 2 consumes them, and both can hand-write a
few to start -- which is what keeps the two stages off each other's critical
path.

Ticket: #2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, TypedDict

REQUIRED_FIELDS = ("text", "token_ids", "span", "label", "behavior", "doc_id")


class BehaviorRecord(TypedDict):
    text: str
    token_ids: list[int]
    span: list[int]  # [start, end), token indices
    label: bool
    behavior: str
    doc_id: str


def validate(rec: dict) -> BehaviorRecord:
    """Return ``rec`` unchanged if it is a well-formed record, else raise ``ValueError``."""
    if not isinstance(rec, dict):
        raise ValueError(f"record must be a dict, got {type(rec).__name__}")
    missing = [f for f in REQUIRED_FIELDS if f not in rec]
    if missing:
        raise ValueError(f"missing field(s): {missing}")
    if not isinstance(rec["text"], str):
        raise ValueError("text must be a str")
    ids = rec["token_ids"]
    # bool is an int subclass; exclude it explicitly.
    if not isinstance(ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        raise ValueError("token_ids must be a list of int")
    span = rec["span"]
    if not (isinstance(span, (list, tuple)) and len(span) == 2 and all(isinstance(s, int) and not isinstance(s, bool) for s in span)):
        raise ValueError(f"span must be [start, end] of two ints, got {span!r}")
    start, end = span
    if not 0 <= start < end <= len(ids):
        raise ValueError(f"span {span!r} must satisfy 0 <= start < end <= len(token_ids)={len(ids)}")
    if not isinstance(rec["label"], bool):
        raise ValueError("label must be a bool")
    for key in ("behavior", "doc_id"):
        if not isinstance(rec[key], str) or not rec[key]:
            raise ValueError(f"{key} must be a non-empty str")
    return rec  # type: ignore[return-value]


def write_jsonl(path: str | Path, records: Iterable[dict]) -> int:
    """Validate every record, write one per line, return the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(validate(rec), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[BehaviorRecord]:
    """Read and validate every record; the error names the offending line."""
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                out.append(validate(json.loads(line)))
            except ValueError as e:
                raise ValueError(f"{path}:{lineno}: {e}") from e
    return out
