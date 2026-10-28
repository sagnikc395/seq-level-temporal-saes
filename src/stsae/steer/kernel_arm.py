"""Arm 7: a Conv-SAE kernel as a steering schedule, with the kernel-selection rule fixed on a held-out split (PLAN.md 3.2, H4).

Ticket: #24.  See PLAN.md for the definition this implements.
"""

from __future__ import annotations


def select_kernel(*args, **kwargs):
    raise NotImplementedError("#24")


def build_kernel_schedule(*args, **kwargs):
    raise NotImplementedError("#24")


