"""Crew allocation by sample average approximation (Phase 6, roadmap 10.3).

Every policy and the oracle go through these functions; only the scenarios differ.

**Pre-positioned mode** (roadmap): all ``budget`` crews are placed before the storm. The average
damage over S scenarios is ``sum_c a_c (L_c + x_c)^-e`` with ``a_c`` the scenario average of
``A_sc``: convex and separable, so the optimum is exact water-filling (:func:`waterfill`):
``L_c + x_c = t a_c^(1/(1+e))`` wherever ``x_c > 0``, the level ``t`` set by the budget. (The
roadmap's greedy + local search approximates this same optimum.) Note what this implies: only
each county's average ``a_c`` matters, never which counties are hit together.

**Recourse mode** (added, ``docs/decisions.md`` 2026-11-29): the planner places x and keeps a
reserve ``K = budget - sum x``. Once a scenario's peaks are known the reserve is sent where it
helps most (water-filling again), each reserve crew worth ``delta`` of a crew placed in advance.
The planner minimizes the scenario average of that second-stage damage
(:func:`recourse_objective`), which is convex in x and depends on the JOINT distribution
(where the reserve is needed depends on all counties at once). Solved by SLSQP with the exact
gradient, started from the pre-positioned optimum and never accepted if worse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def waterfill(L, w, budget) -> tuple[np.ndarray, np.ndarray]:
    """Exact minimizer of ``sum_c A_c (L_c + y_c)^-e`` over y >= 0, sum y = budget, with
    w = A^(1/(1+e)): ``y_c = max(0, t w_c - L_c)``. Vectorized over leading axes (one problem per
    row). Returns (y, t); t = inf where every w is 0 (nothing to restore: y = 0)."""
    L, w = np.broadcast_arrays(np.asarray(L, float), np.asarray(w, float))
    shape = L.shape
    n = shape[-1]
    L2, w2 = L.reshape(-1, n), w.reshape(-1, n)
    B = np.broadcast_to(np.asarray(budget, float), shape[:-1]).reshape(-1)
    if np.any(B < 0) or np.any(w2 < 0) or np.any(L2 <= 0):
        raise ValueError("need budget >= 0, w >= 0 and L > 0")
    pos = w2 > 0
    bp = np.where(pos, L2 / np.where(pos, w2, 1.0), np.inf)  # level where county c starts
    order = np.argsort(bp, axis=1, kind="stable")
    bps = np.take_along_axis(bp, order, 1)
    Wc = np.cumsum(np.take_along_axis(w2, order, 1), axis=1)
    Lc = np.cumsum(np.take_along_axis(L2, order, 1), axis=1)
    with np.errstate(invalid="ignore"):
        g = np.where(np.isfinite(bps), bps * Wc - Lc, np.inf)  # crews used when t = bp_j
    j = np.clip((g <= B[:, None]).sum(axis=1) - 1, 0, n - 1)
    rows = np.arange(len(B))
    Wj, Lj = Wc[rows, j], Lc[rows, j]
    some = Wc[:, -1] > 0
    t = np.where(some, (B + Lj) / np.where(Wj > 0, Wj, 1.0), np.inf)
    y = np.maximum(0.0, np.where(some, t, 0.0)[:, None] * w2 - L2)
    return y.reshape(shape), t.reshape(shape[:-1])


def weights(A, elasticity: float) -> np.ndarray:
    return np.asarray(A, float) ** (1.0 / (1.0 + elasticity))


def allocate(A, L, budget: float, elasticity: float) -> np.ndarray:
    """Pre-positioned optimum for scenarios A (S, n) or (n,): crews x (n,)."""
    A = np.atleast_2d(np.asarray(A, float))
    x, _ = waterfill(L, weights(A.mean(axis=0), elasticity), budget)
    return x


def prepositioned_objective(x, A, L, elasticity: float) -> float:
    A = np.atleast_2d(np.asarray(A, float))
    return float(np.mean((A * (np.asarray(L) + x) ** -elasticity).sum(axis=1)))


def dispatch(
    b, A, reserve: float, elasticity: float, delta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Second stage: crews already at work b (n,), each scenario's A (S, n), a reserve of
    `reserve` crews worth `delta` each. Returns (crews at work u (S, n), water level t (S,))."""
    A = np.atleast_2d(np.asarray(A, float))
    y, t = waterfill(np.broadcast_to(b, A.shape), weights(A, elasticity), delta * reserve)
    return b + y, t


def recourse_objective(x, A, L, budget: float, elasticity: float, delta: float):
    """(average second-stage damage, its gradient in x). K = budget - sum x is the reserve."""
    A = np.atleast_2d(np.asarray(A, float))
    e = elasticity
    K = max(budget - float(np.sum(x)), 0.0)
    u, t = dispatch(np.asarray(L) + x, A, K, e, delta)
    F = float(np.mean((A * u**-e).sum(axis=1)))
    with np.errstate(divide="ignore", over="ignore"):
        reserve_value = np.where(np.isfinite(t), delta * e * t ** -(1 + e), 0.0)  # -dV/dK
    grad = np.mean(-e * A * u ** -(1 + e) + reserve_value[:, None], axis=0)
    return F, grad


@dataclass
class Plan:
    x: np.ndarray  # crews placed before the storm, per county
    reserve: float  # crews held back (0 in pre-positioned mode)
    objective: float  # the planner's own expected damage
    converged: bool = True


def allocate_recourse(
    A, L, budget: float, elasticity: float, delta: float, tol: float = 1e-10, maxiter: int = 300
) -> Plan:
    """Recourse-mode optimum for scenarios A (S, n): crews placed x and reserve K."""
    from scipy.optimize import minimize

    A = np.atleast_2d(np.asarray(A, float))
    L = np.asarray(L, float)
    n = A.shape[1]
    x0 = allocate(A, L, budget, elasticity)
    F0, _ = recourse_objective(x0, A, L, budget, elasticity, delta)
    if budget <= 0 or F0 <= 0:
        return Plan(x0, 0.0, F0)
    scale = budget

    def f(v):
        F, g = recourse_objective(v * scale, A, L, budget, elasticity, delta)
        return F / F0, g * scale / F0

    cons = [{"type": "ineq", "fun": lambda v: 1.0 - v.sum(), "jac": lambda v: -np.ones(n)}]
    res = minimize(
        f,
        x0 / scale,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=cons,
        options={"ftol": tol, "maxiter": maxiter},
    )
    best = Plan(x0, 0.0, F0)
    v = np.clip(res.x, 0.0, 1.0)
    if v.sum() > 1:
        v = v / v.sum()
    x = v * scale
    F, _ = recourse_objective(x, A, L, budget, elasticity, delta)
    if F < best.objective:
        best = Plan(x, max(budget - x.sum(), 0.0), F, bool(res.success))
    return best


def realized_damage(plan_x, reserve: float, A_true, L, elasticity: float, delta: float) -> float:
    """Damage of a plan when the truth (A_true, n) happens: the reserve, if any, is sent where it
    helps most once the true peaks are known."""
    u, _ = dispatch(
        np.asarray(L) + plan_x, np.asarray(A_true, float)[None], reserve, elasticity, delta
    )
    return float((np.asarray(A_true, float) * u[0] ** -elasticity).sum())
