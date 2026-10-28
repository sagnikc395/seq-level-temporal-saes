"""The frozen behavior-record schema shared by Stage 1 and Stage 2
(PLAN.md 6, contract 3).

One record per example::

    {text, token_ids, span: [start, end], label, behavior, doc_id}

Stage 1 produces these files, Stage 2 consumes them, and both can hand-write a
few to start -- which is what keeps the two stages off each other's critical
path.

Ticket: #2.
"""

from __future__ import annotations

REQUIRED_FIELDS = ("text", "token_ids", "span", "label", "behavior", "doc_id")


def write_jsonl(*args, **kwargs):
    raise NotImplementedError("#2")


def read_jsonl(*args, **kwargs):
    raise NotImplementedError("#2")


def validate(*args, **kwargs):
    raise NotImplementedError("#2")
