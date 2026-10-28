"""Residual-stream injection hooks for generation, with norm accounting (PLAN.md 3.2).

alpha=0 must reproduce clean generation bit-identically.

Ticket: #17.  See PLAN.md for the definition this implements.
"""

from __future__ import annotations


def injection_hook(*args, **kwargs):
    raise NotImplementedError("#17")


def rescale_to_alpha(*args, **kwargs):
    raise NotImplementedError("#17")


