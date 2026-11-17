"""alpha sweep and the area under each arm's success-coherence curve (PLAN.md 3.2).

Ticket: #21.  See PLAN.md for the definition this implements.
"""

from __future__ import annotations


def sweep_alpha(records, *args, **kwargs):
    if any(record.get("synthetic", False) for record in records):
        raise ValueError("synthetic behavior records cannot be written to results/stage2/arms.csv")
    raise NotImplementedError("#21")


def success_coherence_auc(*args, **kwargs):
    raise NotImplementedError("#21")


