"""alpha sweep and the area under each arm's success-coherence curve (PLAN.md 3.2).

Ticket: #21.  See PLAN.md for the definition this implements.
"""

from __future__ import annotations

from ..data.behaviors import filter_spans_in_G


def sweep_alpha(records, *args, **kwargs):
    if any(record.get("synthetic", False) for record in records):
        raise ValueError("synthetic behavior records cannot be written to results/stage2/arms.csv")
    # Stage 2 injects at p, so a span inside the burn-in would be graded
    # against positions no Stage 3 model ever fit (#41, PLAN.md 3.3).
    records, _ = filter_spans_in_G(records, "stage2 sweep")
    raise NotImplementedError("#21")


def success_coherence_auc(*args, **kwargs):
    raise NotImplementedError("#21")


