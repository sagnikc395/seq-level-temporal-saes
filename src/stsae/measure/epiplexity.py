"""Epiplexity heuristic: area under the training-loss curve above its final loss, natural vs shuffled token order.  Stage 3's go/no-go (PLAN.md 3.1).

Ticket: #16.  See PLAN.md for the definition this implements.
"""

from __future__ import annotations


def loss_curve_area(*args, **kwargs):
    raise NotImplementedError("#16")


def order_comparison(*args, **kwargs):
    raise NotImplementedError("#16")


