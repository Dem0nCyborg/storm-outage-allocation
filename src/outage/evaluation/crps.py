"""CRPS: the probabilistic counterpart of absolute error (Phase 3).

CRPS(F, y) = integral over x of (F(x) - 1{y <= x})^2
           = 2 * integral over tau in (0, 1) of pinball_tau(y, Q(tau))

so it is in the same units as the target (here: fraction of county customers), lower is better,
and for a point forecast (all mass at p) it equals |y - p| exactly. That is what makes the
Phase 3 models directly comparable with the Phase 2 point models: their CRPS is their MAE.

* ``crps_quantiles``: forecast given as quantiles at levels ``taus``. The quantile function is
  taken piecewise linear between the given levels and flat beyond the outermost ones (no mass
  is invented in the tails), then integrated on a fine tau grid.
* ``crps_samples``: forecast given as samples (ensembles, copula scenarios in Phase 4), via the
  energy form E|X - y| - E|X - X'| / 2.
* ``crps_sample_groups``: the same for many rows that share a small set of sample pools (e.g. a
  county's climatology), computed once per pool.
"""

from __future__ import annotations

import numpy as np

FINE_GRID = 400  # tau points used to integrate the pinball loss


def pinball(y, q, tau: float) -> np.ndarray:
    """Pinball (quantile) loss per row for the tau-quantile prediction q."""
    d = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return np.maximum(tau * d, (tau - 1) * d)


def quantile_function(Q: np.ndarray, taus, grid) -> np.ndarray:
    """Evaluate each row's piecewise-linear quantile function on `grid` (flat outside taus).
    Q: (n, k) sorted per row. Returns (n, len(grid))."""
    taus = np.asarray(taus, dtype=float)
    grid = np.asarray(grid, dtype=float)
    j = np.clip(np.searchsorted(taus, grid, side="right") - 1, 0, len(taus) - 2)
    t0, t1 = taus[j], taus[j + 1]
    w = np.clip((grid - t0) / (t1 - t0), 0.0, 1.0)  # 0 below taus[0], 1 above taus[-1]
    return Q[:, j] * (1 - w) + Q[:, j + 1] * w


def crps_quantiles(y, Q, taus, grid_size: int = FINE_GRID) -> np.ndarray:
    """Per-row CRPS of forecasts given as quantiles. Q: (n, k), columns in the order of taus."""
    y = np.asarray(y, dtype=float)
    Q = np.sort(np.asarray(Q, dtype=float), axis=1)
    taus = np.asarray(taus, dtype=float)
    if Q.ndim != 2 or Q.shape != (len(y), len(taus)):
        raise ValueError(f"Q must be (n_rows, n_taus) = ({len(y)}, {len(taus)}), got {Q.shape}")
    if np.any(np.diff(taus) <= 0) or taus[0] <= 0 or taus[-1] >= 1:
        raise ValueError("taus must be strictly increasing inside (0, 1)")
    if len(taus) == 1:
        return np.abs(y - Q[:, 0])
    grid = (np.arange(grid_size) + 0.5) / grid_size  # midpoint rule on (0, 1)
    qf = quantile_function(Q, taus, grid)
    d = y[:, None] - qf
    loss = np.maximum(grid * d, (grid - 1) * d)
    return 2 * loss.mean(axis=1)


def crps_samples(samples, y: float) -> float:
    """CRPS of one observation against an ensemble / sample draw (roadmap's crps_empirical)."""
    s = np.sort(np.asarray(samples, dtype=float))
    n = len(s)
    term1 = np.abs(s - y).mean()
    # E|X - X'| for the empirical distribution, in O(n log n): sum_i (2i - n + 1) s_i * 2 / n^2
    term2 = (2 * np.arange(n) - n + 1) @ s * 2 / n**2
    return float(term1 - term2 / 2)


def crps_sample_groups(y, group, pools: dict) -> np.ndarray:
    """Per-row CRPS where row i is scored against the sample pool pools[group[i]]."""
    y = np.asarray(y, dtype=float)
    group = np.asarray(group)
    out = np.empty(len(y))
    for g in np.unique(group):
        idx = np.flatnonzero(group == g)
        s = np.sort(np.asarray(pools[g], dtype=float))
        n = len(s)
        spread = (2 * np.arange(n) - n + 1) @ s * 2 / n**2 / 2
        out[idx] = np.abs(y[idx, None] - s[None, :]).mean(axis=1) - spread
    return out
