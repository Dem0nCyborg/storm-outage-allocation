"""Phase 4 figures (viz/copula.py): spatial clustering numbers and that the figures render."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from outage.viz import copula as vc


def test_adjacency_matrix_is_symmetric_and_restricted():
    adj = pd.DataFrame({"fips": ["1", "2", "3"], "neighbor_fips": ["2", "3", "9"]})
    W = vc.adjacency_matrix(adj, ["1", "2", "3"])
    np.testing.assert_array_equal(W, [[0, 1, 0], [1, 0, 1], [0, 1, 0]])


def test_morans_i_signs():
    # a line of 6 counties: smooth pattern clusters, alternating pattern anti-clusters
    W = np.diag(np.ones(5), 1) + np.diag(np.ones(5), -1)
    smooth = np.array([[3, 2, 1, -1, -2, -3.0]])
    alternating = np.array([[1, -1, 1, -1, 1, -1.0]])
    assert vc.morans_i(smooth, W)[0] > 0.5
    assert vc.morans_i(alternating, W)[0] == pytest.approx(-1.0)
    assert np.isnan(vc.morans_i(smooth, np.zeros((6, 6)))[0])
    rng = np.random.default_rng(0)
    assert abs(np.mean(vc.morans_i(rng.standard_normal((2000, 6)), W)) + 1 / 5) < 0.03


def test_spread_labels_keeps_a_minimum_gap():
    out = vc.spread_labels([(1.0, "a", "k"), (1.02, "b", "k"), (5.0, "c", "k")], 0.3)
    ys = [y for y, _, _ in out]
    assert ys == sorted(ys) and min(np.diff(ys)) >= 0.3 - 1e-12 and ys[-1] == 5.0


def _geo():
    return gpd.GeoDataFrame(
        {"fips": ["1", "2", "3"], "STATEFP": ["34", "34", "36"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 2, 2)],
    )


def test_scenario_figure_renders(tmp_path):
    rows = pd.DataFrame({"fips": ["1", "2"], "peak_frac": [0.05, 0.2]})
    X = np.array([[0.01, 0.3], [0.02, 0.1], [0.5, 0.0]])
    fig = vc.scenario_figure(
        "s1",
        rows,
        X,
        X[::-1],
        np.array([0.03, 0.04]),
        _geo(),
        pd.Series({"1": 100.0, "2": 200.0, "3": 50.0}),
        "t",
        "note",
    )
    fig.savefig(tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size > 10_000


def test_dependence_figure_renders(tmp_path):
    curve = pd.DataFrame(
        {
            "tails": "random",
            "mean_d_km": [20, 80, 300],
            "corr": [0.3, 0.2, 0.1],
            "n_pairs": [100, 500, 300],
        }
    )
    params = pd.DataFrame(
        {
            "tails": "random",
            "structure": ["exp_decay", "exp_decay_size_floor"],
            "sill": [0.4, 0.4],
            "length_km": [100.0, 90.0],
            "size_max": [np.nan, 0.5],
            "size_half": [np.nan, 200.0],
        }
    )
    rows = []
    for group, bins in (("distance", ["0-50 km", "50-100 km"]), ("size", ["2-5", "51+"])):
        for b in bins:
            for k, p in (("exp_decay", 0.02), ("independent", 0.01)):
                rows.append(
                    {
                        "tails": "random",
                        "group": group,
                        "bin": b,
                        "structure": k,
                        "n_pairs": 500,
                        "observed_rate": 0.04,
                        "predicted_rate": p,
                    }
                )
    fig = vc.dependence_figure(curve, params, pd.DataFrame(rows), "exp_decay", "random")
    fig.savefig(tmp_path / "d.png")
    assert (tmp_path / "d.png").stat().st_size > 10_000
