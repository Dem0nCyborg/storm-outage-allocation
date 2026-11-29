"""Scores for whole-storm forecasts given as scenarios (Phase 4). Lower is better for all three.

For one storm with n counties, scenarios X (m, n) and outcome y (n,):

* ``variogram_score`` (Scheuerer & Hamill 2015), order p:
      mean over county pairs i < j of ( |y_i - y_j|^p - E|X_i - X_j|^p )^2
  It compares how different each pair of counties is with how different the forecast expects
  them to be, so it reacts to wrong correlation (independent scenarios expect neighbours to
  differ more than they do). Proper; averaged over pairs so a big storm counts as one storm.
* ``energy_score``: E||X - y|| - E||X - X'|| / 2, the multivariate CRPS (Gneiting & Raftery
  2007). Proper, but known to be weak at detecting wrong correlation (Pinson & Tastu 2013).
* ``total_crps``: the CRPS of the storm's regional total (customers out summed over its
  counties). Independence makes the total far too narrow, because county errors cancel.

``pair_exceedance`` gives, for every county pair, whether both outcomes exceeded their own
forecast's 90% quantile and how often the scenarios have both do so (roadmap 8.3). Under
independence the scenarios say ~1%.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist

from outage.evaluation.crps import crps_samples


def _check(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or y.ndim != 1 or X.shape[1] != len(y):
        raise ValueError(f"X must be (n_scenarios, {len(y)}), got {X.shape}")
    return X, y


def variogram_score(X, y, p: float = 0.5, chunk: int = 2000) -> float:
    """Variogram score of order p averaged over the storm's county pairs (nan for one county)."""
    X, y = _check(X, y)
    n = len(y)
    if n < 2:
        return float("nan")
    a, b = np.triu_indices(n, 1)
    total = 0.0
    for s in range(0, len(a), chunk):
        i, j = a[s : s + chunk], b[s : s + chunk]
        expected = (np.abs(X[:, i] - X[:, j]) ** p).mean(axis=0)
        total += float(((np.abs(y[i] - y[j]) ** p - expected) ** 2).sum())
    return total / len(a)


def energy_score(X, y) -> float:
    """Energy score of the scenarios' empirical distribution (all scenario pairs)."""
    X, y = _check(X, y)
    m = len(X)
    term1 = np.linalg.norm(X - y[None, :], axis=1).mean()
    term2 = 2 * pdist(X).sum() / m**2  # mean over all ordered pairs, a = b included
    return float(term1 - term2 / 2)


def total_crps(X, y, weights) -> float:
    """CRPS of the weighted total (e.g. customers out = peak_frac x customers)."""
    X, y = _check(X, y)
    w = np.asarray(weights, float)
    return crps_samples(X @ w, float(y @ w))


def pair_exceedance(X, y, thresholds) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For every county pair i < j: (i, j, observed both above their threshold (0/1), share of
    scenarios with both above)."""
    X, y = _check(X, y)
    t = np.asarray(thresholds, float)
    a, b = np.triu_indices(len(y), 1)
    ex = X > t[None, :]
    observed = ((y > t)[a] & (y > t)[b]).astype(float)
    predicted = (ex[:, a] & ex[:, b]).mean(axis=0)
    return a, b, observed, predicted
