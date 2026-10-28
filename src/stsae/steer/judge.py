"""AxBench-style judge: concept success and fluency.  The judge identity is recorded in every record because the scores depend on it (PLAN.md 3.2).

Ticket: #20.  See PLAN.md for the definition this implements.
"""

from __future__ import annotations


def score(*args, **kwargs):
    raise NotImplementedError("#20")


def replay(*args, **kwargs):
    raise NotImplementedError("#20")


