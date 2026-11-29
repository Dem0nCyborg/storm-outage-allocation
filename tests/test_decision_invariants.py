"""Invariants of the decision layer (roadmap 10.7, plus the recourse mode)."""

import numpy as np
import pytest
from scipy.optimize import minimize

from outage.decision import optimizer as opt
from outage.decision.damage import DamageParams, coefficients, damage, local_crews
from outage.decision.oracle import oracle_allocation, oracle_damage

E = 0.6


def _problem(seed, n=6, S=200):
    rng = np.random.default_rng(seed)
    A = rng.lognormal(0, 1.5, (S, n))
    L = rng.uniform(0.2, 2.0, n)
    return A, L, float(rng.uniform(2, 20))


# ---------------------------------------------------------------- water-filling
@pytest.mark.parametrize("seed", range(5))
def test_waterfill_matches_numeric_optimum(seed):
    A, L, B = _problem(seed)
    a = A.mean(axis=0)
    x = opt.allocate(A, L, B, E)
    assert x.min() >= 0 and x.sum() == pytest.approx(B, rel=1e-10)

    def f(v):
        return (a * (L + v) ** -E).sum()

    r = minimize(
        f,
        np.full(len(a), B / len(a)),
        method="SLSQP",
        bounds=[(0, None)] * len(a),
        constraints=[{"type": "eq", "fun": lambda v: v.sum() - B}],
        options={"ftol": 1e-14, "maxiter": 2000},
    )
    assert f(x) <= r.fun + 1e-9 * abs(r.fun)


def test_waterfill_vectorized_rows_are_independent():
    rng = np.random.default_rng(1)
    L, w, B = rng.uniform(0.1, 2, (4, 5)), rng.uniform(0, 3, (4, 5)), rng.uniform(0, 9, 4)
    y, _ = opt.waterfill(L, w, B)
    for i in range(4):
        yi, _ = opt.waterfill(L[i], w[i], B[i])
        np.testing.assert_allclose(y[i], yi)
    np.testing.assert_allclose(y.sum(axis=1), B)


def test_waterfill_zero_weights_and_zero_budget():
    y, t = opt.waterfill(np.ones(3), np.zeros(3), 5.0)
    assert np.all(y == 0) and np.isinf(t)
    y, _ = opt.waterfill(np.ones(3), np.array([1.0, 0.0, 2.0]), 0.0)
    assert np.all(y == 0)
    y, _ = opt.waterfill(np.ones(3), np.array([1.0, 0.0, 2.0]), 4.0)
    assert y[1] == 0 and y.sum() == pytest.approx(4.0)


# ---------------------------------------------------------------- roadmap 10.7
@pytest.mark.parametrize("seed", range(3))
def test_oracle_regret_is_zero(seed):
    A, L, B = _problem(seed)
    truth = A[0]
    D_or = oracle_damage(truth, L, B, E)
    x = opt.allocate(truth[None], L, B, E)
    assert opt.realized_damage(x, 0.0, truth, L, E, 0.5) == pytest.approx(D_or, rel=1e-12)
    plan = opt.allocate_recourse(truth[None], L, B, E, 0.5)
    assert opt.realized_damage(plan.x, plan.reserve, truth, L, E, 0.5) == pytest.approx(
        D_or, rel=1e-9
    )


@pytest.mark.parametrize("seed", range(5))
def test_all_regrets_nonnegative(seed):
    A, L, B = _problem(seed)
    rng = np.random.default_rng(seed + 100)
    for _ in range(10):
        truth = rng.lognormal(0, 1.5, A.shape[1])
        D_or = oracle_damage(truth, L, B, E)
        x = opt.allocate(A, L, B, E)
        assert opt.realized_damage(x, 0.0, truth, L, E, 0.5) >= D_or * (1 - 1e-12)
        plan = opt.allocate_recourse(A[:50], L, B, E, 0.8)
        assert opt.realized_damage(plan.x, plan.reserve, truth, L, E, 0.8) >= D_or * (1 - 1e-12)


def test_more_crews_never_increases_damage():
    A, L, _ = _problem(3)
    truth = A[7]
    budgets = [0.0, 1.0, 2.5, 5.0, 10.0, 40.0]
    oracle = [oracle_damage(truth, L, b, E) for b in budgets]
    policy = [opt.realized_damage(opt.allocate(A, L, b, E), 0.0, truth, L, E, 0.5) for b in budgets]
    assert all(np.diff(oracle) <= 1e-12) and all(np.diff(policy) <= 1e-12)
    for b0, b1 in zip(budgets, budgets[1:], strict=False):  # each county gets at least as many
        assert np.all(opt.allocate(A, L, b1, E) >= opt.allocate(A, L, b0, E) - 1e-12)


def test_point_forecast_is_degenerate_distribution():
    A, L, B = _problem(4)
    one = A[:1]
    many = np.repeat(one, 50, axis=0)
    np.testing.assert_allclose(opt.allocate(one, L, B, E), opt.allocate(many, L, B, E))
    p1 = opt.allocate_recourse(one, L, B, E, 0.5)
    p2 = opt.allocate_recourse(many, L, B, E, 0.5)
    np.testing.assert_allclose(p1.x, p2.x, atol=1e-9)
    assert p1.reserve == p2.reserve == 0.0


# ---------------------------------------------------------------- the copula question
def test_prepositioned_allocation_ignores_dependence():
    """Same marginal samples, different joint (columns shuffled independently): identical
    pre-positioned allocation. This is why the recourse mode exists."""
    A, L, B = _problem(5, S=400)
    rng = np.random.default_rng(0)
    shuffled = np.column_stack([rng.permutation(A[:, i]) for i in range(A.shape[1])])
    np.testing.assert_allclose(opt.allocate(A, L, B, E), opt.allocate(shuffled, L, B, E))


def test_recourse_depends_on_dependence():
    L, B = np.array([0.2, 0.2]), 4.0
    anti = np.array([[100.0, 1.0], [1.0, 100.0]] * 50)
    together = np.array([[100.0, 100.0], [1.0, 1.0]] * 50)  # same marginals as `anti`
    np.testing.assert_allclose(opt.allocate(anti, L, B, E), opt.allocate(together, L, B, E))
    pa = opt.allocate_recourse(anti, L, B, E, 0.8)
    pt = opt.allocate_recourse(together, L, B, E, 0.8)
    assert pa.reserve > 3.5 and pt.reserve == 0.0


def test_recourse_matches_grid_search():
    L, B, d = np.array([0.2, 0.2]), 4.0, 0.8
    A = np.array([[100.0, 100.0], [100.0, 1.0], [1.0, 100.0], [1.0, 1.0]] * 25)
    plan = opt.allocate_recourse(A, L, B, E, d)
    grid = np.linspace(0, B, 161)
    best = min(
        opt.recourse_objective(np.array([a, b]), A, L, B, E, d)[0]
        for a in grid
        for b in grid
        if a + b <= B + 1e-12
    )
    assert plan.objective <= best * (1 + 1e-9)


def test_recourse_never_worse_than_prepositioned_for_the_planner():
    A, L, B = _problem(6, S=100)
    x0 = opt.allocate(A, L, B, E)
    for d in (0.25, 0.5, 0.9):
        plan = opt.allocate_recourse(A, L, B, E, d)
        assert plan.objective <= opt.recourse_objective(x0, A, L, B, E, d)[0] + 1e-12
        assert plan.x.min() >= 0 and plan.x.sum() + plan.reserve == pytest.approx(B)


@pytest.mark.parametrize("K_zero", [False, True])
def test_recourse_gradient(K_zero):
    A, L, B = _problem(7, S=60, n=5)
    x = opt.allocate(A, L, B, E) if K_zero else np.random.default_rng(0).uniform(0, 1, 5)
    _, g = opt.recourse_objective(x, A, L, B, E, 0.5)
    h = 1e-6
    for i in range(5):
        step = h * np.eye(5)[i]
        if K_zero:  # only decreasing x is feasible at sum x = B
            num = (
                -(
                    opt.recourse_objective(x - step, A, L, B, E, 0.5)[0]
                    - opt.recourse_objective(x, A, L, B, E, 0.5)[0]
                )
                / h
            )
            assert g[i] == pytest.approx(num, rel=1e-4, abs=1e-6 * np.abs(g).max())
        else:
            num = (
                opt.recourse_objective(x + step, A, L, B, E, 0.5)[0]
                - opt.recourse_objective(x - step, A, L, B, E, 0.5)[0]
            ) / (2 * h)
            assert g[i] == pytest.approx(num, rel=1e-5)


# ---------------------------------------------------------------- damage function
def test_customers_per_crew_is_a_scale_factor():
    """Doubling customers_per_crew (with own crews and budget in the same units) leaves the
    allocation shares and the percentage regret unchanged."""
    rng = np.random.default_rng(2)
    cust, peaks = rng.uniform(1e4, 5e5, 6), rng.uniform(0, 0.3, (100, 6))
    hours, truth = rng.uniform(2, 40, (100, 6)), rng.uniform(0, 0.3, 6)
    out = []
    for cpc in (100.0, 200.0):
        p = DamageParams(E, cpc, 0.03)
        L = local_crews(cust, p)
        B = 0.5 * (peaks.mean(axis=0) @ cust) / cpc
        A, At = coefficients(peaks, cust, hours, p), coefficients(truth, cust, hours[0], p)
        x = opt.allocate(A, L, B, E)
        D, D_or = opt.realized_damage(x, 0, At, L, E, 0.5), oracle_damage(At, L, B, E)
        out.append((x / B, (D - D_or) / D_or))
    np.testing.assert_allclose(out[0][0], out[1][0], rtol=1e-9)
    assert out[0][1] == pytest.approx(out[1][1], rel=1e-9)


def test_damage_matches_roadmap_formula():
    """O x h x (r / crews)^e with r = O / customers_per_crew (roadmap 10.1)."""
    p = DamageParams(0.6, 250.0, 0.03)
    peak, cust, hours, crews = 0.1, 20000.0, 12.0, 3.0
    out = peak * cust
    expected = out * hours * ((out / 250.0) / crews) ** 0.6
    A = coefficients(peak, cust, hours, p)
    assert damage(np.array([A]), np.array([crews]), 0.6) == pytest.approx(expected)


def test_damage_rejects_no_crews():
    with pytest.raises(ValueError):
        damage(np.ones(2), np.array([1.0, 0.0]), 0.6)


def test_oracle_allocation_uses_the_whole_budget():
    A, L, B = _problem(8)
    assert oracle_allocation(A[0], L, B, E).sum() == pytest.approx(B)
