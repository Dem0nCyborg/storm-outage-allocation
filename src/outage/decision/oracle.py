"""Hindsight-optimal allocation (Phase 6, roadmap 10.4).

The same optimizer as every policy, fed the single true outcome instead of scenarios. With
perfect foresight a reserve is never worth holding (a late crew is worth delta < 1 of a crew in
place), so the oracle is the pre-positioned optimum on the truth in both modes; every policy's
crews at work are a feasible choice for it, so regret is never negative.
"""

from __future__ import annotations

import numpy as np

from outage.decision.optimizer import allocate


def oracle_allocation(A_true, L, budget: float, elasticity: float) -> np.ndarray:
    return allocate(np.asarray(A_true, float)[None], L, budget, elasticity)


def oracle_damage(A_true, L, budget: float, elasticity: float) -> float:
    A_true = np.asarray(A_true, float)
    x = oracle_allocation(A_true, L, budget, elasticity)
    return float((A_true * (np.asarray(L) + x) ** -elasticity).sum())
