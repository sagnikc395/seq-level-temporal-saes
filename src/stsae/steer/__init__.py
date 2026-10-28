"""Stage 2 -- intervention (PLAN.md 3.2, H2/H3).

Eight arms, one injection mechanism, one norm budget.  An arm is a ``[K, d]``
schedule added to the residual stream at positions T .. T+K-1; the arms differ
only in that schedule, and every schedule is rescaled to the same total
Frobenius norm at the registry boundary.

Owner: Harish.  ``clamping.py`` moved here from ``eval/`` -- dynamic motif
clamping is an intervention, not a reconstruction metric.
"""
