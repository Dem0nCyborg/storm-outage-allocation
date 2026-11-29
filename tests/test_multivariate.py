"""Phase 4: whole-storm scores (evaluation/multivariate.py) and the 2023 choice (copula_val)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage.evaluation import copula_val as cv
from outage.evaluation import multivariate as mv
from outage.evaluation.crps import crps_samples


def test_point_forecasts_score_their_distance():
    y = np.array([0.1, 0.3, 0.2])
    x = np.array([0.2, 0.1, 0.2])
    X = np.repeat(x[None, :], 5, axis=0)
    assert mv.energy_score(X, y) == pytest.approx(np.linalg.norm(x - y))
    assert mv.variogram_score(np.repeat(y[None, :], 5, axis=0), y) == pytest.approx(0)
    w = np.array([100.0, 200.0, 50.0])
    assert mv.total_crps(X, y, w) == pytest.approx(abs(x @ w - y @ w))


def test_energy_score_in_one_dimension_is_the_crps():
    rng = np.random.default_rng(1)
    s = rng.normal(size=300)
    assert mv.energy_score(s[:, None], np.array([0.4])) == pytest.approx(crps_samples(s, 0.4))


def test_variogram_score_prefers_the_right_correlation():
    rng = np.random.default_rng(2)
    R = np.array([[1, 0.9, 0.9], [0.9, 1, 0.9], [0.9, 0.9, 1.0]])
    L = np.linalg.cholesky(R)
    vs_true, vs_ind, es_true, es_ind = [], [], [], []
    for _ in range(300):
        y = L @ rng.standard_normal(3)
        E = rng.standard_normal((500, 3))
        vs_true.append(mv.variogram_score(E @ L.T, y))
        vs_ind.append(mv.variogram_score(E, y))
        es_true.append(mv.energy_score(E @ L.T, y))
        es_ind.append(mv.energy_score(E, y))
    assert np.mean(vs_true) < 0.8 * np.mean(vs_ind)
    assert np.mean(es_true) < np.mean(es_ind)


def test_total_crps_penalizes_independence_when_counties_move_together():
    rng = np.random.default_rng(3)
    n = 10
    R = np.full((n, n), 0.7) + 0.3 * np.eye(n)
    L = np.linalg.cholesky(R)
    w = np.ones(n)
    dep, ind = [], []
    for _ in range(300):
        y = L @ rng.standard_normal(n)
        E = rng.standard_normal((400, n))
        dep.append(mv.total_crps(E @ L.T, y, w))
        ind.append(mv.total_crps(E, y, w))
    assert np.mean(dep) < np.mean(ind)


def test_variogram_chunks_do_not_change_the_result_and_one_county_is_nan():
    rng = np.random.default_rng(4)
    X, y = rng.random((50, 30)), rng.random(30)
    assert mv.variogram_score(X, y, chunk=7) == pytest.approx(mv.variogram_score(X, y))
    assert np.isnan(mv.variogram_score(X[:, :1], y[:1]))
    with pytest.raises(ValueError):
        mv.variogram_score(X, y[:5])


def test_pair_exceedance():
    X = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    y = np.array([1.0, 1.0, 0.0])
    a, b, obs, pred = mv.pair_exceedance(X, y, [0.5, 0.5, 0.5])
    assert list(zip(a, b, strict=True)) == [(0, 1), (0, 2), (1, 2)]
    np.testing.assert_array_equal(obs, [1, 0, 0])
    np.testing.assert_allclose(pred, [0.5, 0.25, 0.25])


# ---------------------------------------------------------------- the choice on 2023
STRUCT = ["independent", "exchangeable", "exp_decay", "exp_decay_floor"]


def _diffs(clear_wins):
    """Bootstrap table where (model, reference) pairs in clear_wins are 'model better'."""
    rows = [{"model": m, "reference": r, "metric": "variogram",
             "verdict": "model better" if (m, r) in clear_wins else "no clear difference"}
            for m, r in cv.ordered_pairs(STRUCT)]  # fmt: skip
    return pd.DataFrame(rows)


def test_ordered_pairs_put_the_more_complex_structure_first():
    assert cv.ordered_pairs(["a", "b", "c"]) == [("b", "a"), ("c", "a"), ("c", "b")]


def test_tie_rule_picks_the_simplest_structure_nobody_beats_clearly():
    every = {(m, "independent") for m in STRUCT[1:]}
    assert cv.choose_structure(_diffs(set()), STRUCT, "variogram") == "independent"
    assert cv.choose_structure(_diffs(every), STRUCT, "variogram") == "exchangeable"
    wins = every | {("exp_decay", "exchangeable"), ("exp_decay_floor", "exchangeable")}
    assert cv.choose_structure(_diffs(wins), STRUCT, "variogram") == "exp_decay"
    # a more complex structure beating exp_decay clearly moves the choice on
    wins2 = wins | {("exp_decay_floor", "exp_decay")}
    assert cv.choose_structure(_diffs(wins2), STRUCT, "variogram") == "exp_decay_floor"
    # only the primary metric counts
    other = _diffs(every).assign(metric="energy")
    assert cv.choose_structure(other, STRUCT, "variogram") == "independent"


def test_bootstrap_scores_compares_every_pair_on_each_metric():
    rng = np.random.default_rng(5)
    rows = []
    for s in range(40):
        for k, shift in zip(STRUCT, [0.0, -0.1, -0.2, -0.2], strict=True):
            base = rng.random() + 1
            scores = {"variogram": base + shift, "energy": base, "total_crps": base}
            rows.append({"storm_id": f"s{s}", "structure": k, "total_out": 1000 + s, **scores})
    sc = pd.DataFrame(rows)

    class B:
        n_resamples, seed, level = 200, 1, 0.95

    d = cv.bootstrap_scores(sc, STRUCT, B)
    assert set(d["metric"]) == {m for x in cv.METRICS for m in (x, f"{x}_top_decile")}
    assert len(d) == len(cv.ordered_pairs(STRUCT)) * 2 * len(cv.METRICS)


def test_tail_table_groups_by_distance_and_size():
    pairs = pd.DataFrame({"structure": ["independent"] * 4, "d_km": [10, 60, 60, 300],
                          "n": [3, 3, 60, 60], "observed": [1, 0, 1, 1],
                          "predicted": [0.01, 0.01, 0.02, 0.02]})  # fmt: skip
    t = cv.tail_table(pairs, [0, 50, 100, 1000])
    allrow = t[t["group"] == "all"].iloc[0]
    assert allrow["n_pairs"] == 4 and allrow["observed_rate"] == 0.75
    size = t[t["group"] == "size"].set_index("bin")
    assert size.loc["2-5", "n_pairs"] == 2 and size.loc["51+", "observed_rate"] == 1.0
    dist = t[t["group"] == "distance"].set_index("bin")
    assert dist.loc["50-100 km", "n_pairs"] == 2
