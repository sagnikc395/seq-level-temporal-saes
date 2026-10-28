"""Single-position, window (K in {2,4,6,8}), and matched-control linear probes.

The matched control -- the best single position plus K-1 positions from an
unrelated document -- is part of the definition of the gap, not an extra.

Ticket: #11.  See PLAN.md for the definition this implements.
"""

from __future__ import annotations


def train_single(*args, **kwargs):
    raise NotImplementedError("#11")


def train_window(*args, **kwargs):
    raise NotImplementedError("#11")


def train_control(*args, **kwargs):
    raise NotImplementedError("#11")


